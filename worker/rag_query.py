import requests
from qdrant_client import QdrantClient  # type: ignore
from qdrant_client.http.models import VectorParams  # type: ignore
from config import QDRANT_URL, QDRANT_COLLECTION, OLLAMA_URL, OLLAMA_MODEL, QDRANT_VECTOR_SIZE
from embedder import embed_text  # Your function that turns text into vectors

# ------------------------------
# Initialize Qdrant collection
# ------------------------------
def init_qdrant_collection(vector_size=QDRANT_VECTOR_SIZE, distance="Cosine"):
    qc = QdrantClient(url=QDRANT_URL)
    # Only create collection if it doesn't exist
    try:
        existing = qc.get_collection(QDRANT_COLLECTION)
        print(f"Qdrant collection '{QDRANT_COLLECTION}' already exists with {existing.points_count} points.")
    except:
        # Collection doesn't exist, create it
        qc.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=distance)
        )
        print(f"Qdrant collection '{QDRANT_COLLECTION}' created.")
    return qc

# ------------------------------
# Search Qdrant
# ------------------------------
def search_qdrant(query_vector, top_k=5):
    qc = QdrantClient(url=QDRANT_URL)
    from qdrant_client.models import PointIdsList, VectorParams  # type: ignore
    
    # Use query_points for similarity search
    results = qc.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        limit=top_k,
        with_payload=True
    )
    return results.points

def search_qdrant_filtered(query_vector, filename, top_k=5):
    """Search Qdrant with filename filter to only get chunks from specific PDF"""
    qc = QdrantClient(url=QDRANT_URL)
    from qdrant_client.models import Filter, FieldCondition, MatchValue  # type: ignore
    
    # Create filter for specific filename
    filter_condition = Filter(
        must=[
            FieldCondition(
                key="filename",
                match=MatchValue(value=filename)
            )
        ]
    )
    
    # Use query_points with filter
    results = qc.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        query_filter=filter_condition,
        limit=top_k,
        with_payload=True
    )
    return results.points

# ------------------------------
# Call Ollama for generation
# ------------------------------
def call_ollama(prompt, temperature=0.0, timeout=120):
    url = f"{OLLAMA_URL}/api/generate"
    body = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "temperature": temperature,
        "stream": False
    }
    try:
        print(f"🤖 Calling Ollama (timeout: {timeout}s)...")
        res = requests.post(url, json=body, timeout=timeout)
        res.raise_for_status()
        data = res.json()
        if isinstance(data, dict) and "response" in data:
            print(f"✅ Got response from Ollama ({len(data['response'])} chars)")
            return data["response"]
        return str(data)
    except requests.exceptions.Timeout:
        print(f"❌ Ollama timeout after {timeout}s")
        return "I apologize, but the request timed out. Please try again with a shorter question or wait a moment for the system to recover."
    except Exception as e:
        print(f"❌ Ollama error: {e}")
        return f"Error: {str(e)}"

# ------------------------------
# RAG query function
# ------------------------------
def rag_query(question, top_k=5):
    # Embed the question
    q_vec = embed_text([question])[0]

    # Search Qdrant
    hits = search_qdrant(q_vec, top_k=top_k)

    # Extract text and metadata from payloads
    context_pieces = []
    sources = []
    
    for idx, h in enumerate(hits):
        payload = h.payload if hasattr(h, "payload") else h["payload"]
        text = payload.get("text") if isinstance(payload, dict) else payload
        context_pieces.append(text)
        
        # Extract source information
        source_info = {
            "chunk_id": idx + 1,
            "score": float(h.score) if hasattr(h, "score") else 0.0,
            "text_preview": text[:150] + "..." if len(text) > 150 else text,
            "source_file": payload.get("filename", "Unknown") if isinstance(payload, dict) else "Unknown",
            "chunk_index": payload.get("chunk_index", -1) if isinstance(payload, dict) else -1
        }
        sources.append(source_info)

    # Build prompt with retrieved context
    context = "\n\n---\n\n".join(context_pieces)
    prompt = f"""You are an assistant that answers questions using the provided context.

Context:
{context}

Question:
{question}

Answer (use only the context and say 'I don't know' when the context doesn't contain the answer):
"""
    
    answer = call_ollama(prompt)
    
    # Return answer with sources
    return {
        "answer": answer,
        "sources": sources,
        "context_used": len(context_pieces)
    }


# ------------------------------
# quiz function
# ------------------------------
def generate_quiz_from_context(context_text: str, num_questions: int = 5, difficulty: str = "medium"):
    """
    Génère un quiz à choix multiples basé sur le texte fourni avec un parsing JSON robuste.
    """
    import json
    import re
    
    # Truncate context if too long (keep first 3000 chars to avoid overwhelming the LLM)
    if len(context_text) > 3000:
        context_text = context_text[:3000] + "..."
    
    # More explicit prompt with JSON-only requirement for multiple choice questions
    prompt = f"""You are an educational assistant. Based on the following text, generate EXACTLY {num_questions} multiple choice quiz questions.

Difficulty level: {difficulty}

IMPORTANT: Return ONLY a valid JSON array, nothing else. No explanations, no markdown, no code blocks.

Each question must have:
- A clear question
- Exactly 4 options labeled A, B, C, D
- The correct answer letter (A, B, C, or D)
- A detailed explanation of why the answer is correct (for learning/review)

Format:
[
    {{
        "question": "What is...?",
        "options": {{
            "A": "First option",
            "B": "Second option", 
            "C": "Third option",
            "D": "Fourth option"
        }},
        "correct_answer": "A",
        "explanation": "Detailed explanation of why A is correct, including context and helping the user learn the concept."
    }}
]

Text:
{context_text}

Return the JSON array now:"""
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Get response from LLM
            response = call_ollama(prompt, temperature=0.3 if attempt == 0 else 0.5)
            
            # Try to extract JSON from the response
            quiz_data = extract_json_from_text(response)
            
            # Validate the structure
            if not isinstance(quiz_data, list):
                raise ValueError("Response is not a JSON array")
            
            if len(quiz_data) == 0:
                raise ValueError("Quiz array is empty")
            
            # Validate each question has required fields
            for i, item in enumerate(quiz_data):
                if not isinstance(item, dict):
                    raise ValueError(f"Item {i} is not a dictionary")
                if "question" not in item:
                    raise ValueError(f"Item {i} missing 'question' field")
                if "options" not in item:
                    raise ValueError(f"Item {i} missing 'options' field")
                if "correct_answer" not in item:
                    raise ValueError(f"Item {i} missing 'correct_answer' field")
                
                # Validate options structure
                options = item.get("options", {})
                if not isinstance(options, dict):
                    raise ValueError(f"Item {i} options is not a dictionary")
                if not all(key in options for key in ["A", "B", "C", "D"]):
                    raise ValueError(f"Item {i} missing one or more option keys (A, B, C, D)")
                
                # Validate correct answer
                if item["correct_answer"] not in ["A", "B", "C", "D"]:
                    raise ValueError(f"Item {i} correct_answer must be A, B, C, or D")
            
            # Success! Return the validated quiz
            return json.dumps(quiz_data, ensure_ascii=False, indent=2)
            
        except Exception as e:
            print(f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}")
            if attempt < max_retries - 1:
                # Modify prompt for retry with even more explicit instructions
                prompt = f"""Generate {num_questions} multiple choice questions in PURE JSON format.

Text: {context_text[:2000]}

Return ONLY this format:
[{{"question":"Q1?","options":{{"A":"opt1","B":"opt2","C":"opt3","D":"opt4"}},"correct_answer":"A"}}]"""
            else:
                # Last attempt failed, return a fallback quiz
                fallback = [
                    {
                        "question": "What is the main topic discussed in the document?",
                        "options": {
                            "A": "Please refer to the document",
                            "B": "Content varies based on document",
                            "C": "Review the material for details",
                            "D": "All of the above"
                        },
                        "correct_answer": "D"
                    }
                ]
                return json.dumps(fallback, ensure_ascii=False, indent=2)



def generate_quiz_from_pdf_rag(filename: str, num_questions: int = 5, difficulty: str = "medium"):
    """
    Génère un quiz en utilisant RAG pour récupérer des chunks pertinents au lieu du PDF complet.
    Cette approche résout le problème de contexte trop long.
    """
    import json
    
    # Create diverse queries to retrieve different chunks from the document
    query_templates = [
        "main concepts and key information",
        "important definitions and terminology", 
        "key facts and data",
        "fundamental principles and theories",
        "significant examples and applications"
    ]
    
    # Retrieve diverse chunks from the document - FILTERED BY FILENAME
    all_chunks = []
    seen_texts = set()
    
    print(f"📚 Generating quiz from: {filename}")
    
    for query in query_templates[:3]:  # Use first 3 query types to get diverse content
        q_vec = embed_text([query])[0]
        # Filter by filename to only get chunks from this specific PDF
        hits = search_qdrant_filtered(q_vec, filename, top_k=3)
        
        for h in hits:
            payload = h.payload if hasattr(h, "payload") else h["payload"]
            text = payload.get("text") if isinstance(payload, dict) else payload
            
            # Avoid duplicates
            if text not in seen_texts:
                all_chunks.append(text)
                seen_texts.add(text)
    
    # If we didn't get enough chunks, do a broader search
    if len(all_chunks) < 5:
        q_vec = embed_text(["document content overview"])[0]
        hits = search_qdrant_filtered(q_vec, filename, top_k=10)
        
        for h in hits:
            payload = h.payload if hasattr(h, "payload") else h["payload"]
            text = payload.get("text") if isinstance(payload, dict) else payload
            
            if text not in seen_texts:
                all_chunks.append(text)
                seen_texts.add(text)
                if len(all_chunks) >= 8:
                    break
    
    print(f"Retrieved {len(all_chunks)} unique chunks from {filename} for quiz generation")
    
    # Combine chunks with manageable size
    combined_context = "\n\n---\n\n".join(all_chunks[:8])  # Limit to 8 chunks
    
    # Truncate to safe size (around 2500 chars to leave room for prompt)
    if len(combined_context) > 2500:
        combined_context = combined_context[:2500] + "..."
    
    # Generate quiz using the combined context
    return generate_quiz_from_context(combined_context, num_questions, difficulty)


def extract_json_from_text(text: str):
    """
    Extrait un JSON array depuis du texte qui peut contenir du markdown ou du texte supplémentaire.
    """
    import json
    import re
    
    # Try 1: Direct JSON parsing
    try:
        return json.loads(text.strip())
    except:
        pass
    
    # Try 2: Extract from markdown code blocks
    # Look for ```json ... ``` or ``` ... ```
    code_block_pattern = r'```(?:json)?\s*(\[.*?\])\s*```'
    matches = re.findall(code_block_pattern, text, re.DOTALL)
    if matches:
        try:
            return json.loads(matches[0])
        except:
            pass
    
    # Try 3: Find JSON array pattern in text
    # Look for [ ... ] pattern
    array_pattern = r'\[\s*\{.*?\}\s*\]'
    matches = re.findall(array_pattern, text, re.DOTALL)
    if matches:
        # Try each match (take the longest one, likely to be the full array)
        matches_sorted = sorted(matches, key=len, reverse=True)
        for match in matches_sorted:
            try:
                return json.loads(match)
            except:
                # Try to fix common JSON issues
                fixed = match.replace("'", '"')  # Replace single quotes
                fixed = re.sub(r'(\w+):', r'"\1":', fixed)  # Add quotes to keys
                try:
                    return json.loads(fixed)
                except:
                    continue
    
    # Try 4: Look for multiple question/answer objects
    qa_pattern = r'\{\s*["\']?question["\']?\s*:\s*["\']([^"\']+)["\']\s*,\s*["\']?answer["\']?\s*:\s*["\']([^"\']+)["\']\s*\}'
    matches = re.findall(qa_pattern, text, re.IGNORECASE)
    if matches:
        return [{"question": q, "answer": a} for q, a in matches]
    
    # If all else fails, raise an exception
    raise ValueError(f"Could not extract valid JSON from response. Response text: {text[:500]}")

