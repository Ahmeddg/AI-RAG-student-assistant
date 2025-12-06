import os
import json
import re
from typing import List, Dict, Optional
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from models.smart_resource_ranker import SmartResourceRanker
from config import OLLAMA_URL, OLLAMA_MODEL

# Try to import Firecrawl
try:
    from firecrawl import FirecrawlApp
    HAS_FIRECRAWL = True
except ImportError:
    HAS_FIRECRAWL = False

def get_llm():
    return Ollama(base_url=OLLAMA_URL, model=OLLAMA_MODEL)

def clean_json_string(s: str) -> str:
    """Clean JSON string from markdown code blocks and other noise"""
    s = re.sub(r'```json\s*', '', s)
    s = re.sub(r'```\s*', '', s)
    return s.strip()

def extract_json(response: str) -> dict:
    """Extract JSON from LLM response"""
    try:
        cleaned = clean_json_string(response)
        json_match = re.search(r'\{[\s\S]*\}', cleaned)
        if json_match:
            json_str = json_match.group(0)
            return json.loads(json_str)
        raise ValueError("No JSON found")
    except Exception as e:
        print(f"JSON extraction error: {e}")
        raise

def generate_subtopics(topic: str, difficulty: str = "beginner") -> List[Dict]:
    """
    Step 1: Break down the main topic into subtopics with descriptions
    """
    llm = get_llm()
    
    prompt = PromptTemplate(
        input_variables=["topic", "difficulty"],
        template="""Break down "{topic}" into detailed subtopics for {difficulty} level learners.

Return ONLY valid JSON with this structure:

{{
  "subtopics": [
    {{
      "name": "Subtopic Name",
      "description": "Detailed description of what this subtopic covers",
      "importance": "Why this subtopic is important for learning {topic}",
      "search_keywords": ["keyword1", "keyword2"]
    }}
  ]
}}

Create 5-8 subtopics that cover the topic comprehensively. Return ONLY JSON."""
    )
    
    print(f"🔍 Step 1: Breaking down '{topic}' into subtopics...")
    response = llm.invoke(prompt.format(topic=topic, difficulty=difficulty))
    
    print(f"LLM Response (first 300 chars): {response[:300]}")
    
    try:
        data = extract_json(response)
        subtopics = data.get("subtopics", [])
        print(f"✅ Generated {len(subtopics)} subtopics")
        return subtopics
    except Exception as e:
        print(f"❌ Error parsing subtopics: {e}")
        # Fallback
        return [
            {
                "name": f"{topic} Basics",
                "description": f"Introduction to {topic}",
                "importance": "Foundation knowledge",
                "search_keywords": [topic, "basics", "tutorial"]
            }
        ]

def find_resources_for_subtopic(subtopic: Dict, topic: str, difficulty: str, use_search: bool) -> List[Dict]:
    """
    Step 2: Find resources for a specific subtopic
    """
    resources = []
    firecrawl_api_key = os.environ.get("FIRECRAWL_API_KEY")
    
    # Build search query
    search_query = f"{topic} {subtopic['name']}"
    if subtopic.get('search_keywords'):
        search_query += " " + " ".join(subtopic['search_keywords'][:3])
    
    # Try Firecrawl if enabled
    if use_search and HAS_FIRECRAWL and firecrawl_api_key:
        try:
            print(f"  🔎 Searching web for: {subtopic['name']}...")
            app = FirecrawlApp(api_key=firecrawl_api_key)
            # Correct API call - search_query is the only positional argument
            search_results = app.search(search_query)
            
            if isinstance(search_results, dict) and 'data' in search_results:
                for res in search_results['data'][:5]:
                    resources.append({
                        "title": res.get('title', 'Resource'),
                        "type": _determine_resource_type(res.get('url', '')),
                        "url": res.get('url', '#'),
                        "description": res.get('description', '')[:200],
                        "difficulty": difficulty,
                        "tags": ["web-search", "real-time"]
                    })
            elif isinstance(search_results, list):
                for res in search_results[:5]:
                    resources.append({
                        "title": res.get('title', 'Resource'),
                        "type": _determine_resource_type(res.get('url', '')),
                        "url": res.get('url', '#'),
                        "description": res.get('snippet', '')[:200],
                        "difficulty": difficulty,
                        "tags": ["web-search"]
                    })
            
            print(f"  ✅ Found {len(resources)} resources from web search")
        except Exception as e:
            print(f"  ⚠️ Firecrawl error: {e}")
    
    # Fallback: Ask LLM for resources
    if not resources:
        print(f"  🤖 Generating resources via LLM for: {subtopic['name']}...")
        resources = _generate_llm_resources(subtopic, topic, difficulty)
    
    return resources

def _determine_resource_type(url: str) -> str:
    """Determine resource type from URL"""
    url_lower = url.lower()
    if 'youtube.com' in url_lower or 'vimeo' in url_lower:
        return 'video'
    elif 'github.com' in url_lower:
        return 'interactive'
    elif 'docs.' in url_lower or 'documentation' in url_lower:
        return 'documentation'
    return 'article'

def _generate_llm_resources(subtopic: Dict, topic: str, difficulty: str) -> List[Dict]:
    """Generate resources using LLM"""
    llm = get_llm()
    
    prompt = f"""For the subtopic "{subtopic['name']}" in learning "{topic}", suggest 3-5 high-quality resources.

Return ONLY a JSON array:
[
  {{
    "title": "Resource Title",
    "type": "video|article|documentation|interactive",
    "url": "https://example.com",
    "description": "Brief description",
    "difficulty": "{difficulty}",
    "tags": ["tag1"]
  }}
]"""
    
    try:
        response = llm.invoke(prompt)
        cleaned = clean_json_string(response)
        # Try to extract array
        array_match = re.search(r'\[[\s\S]*\]', cleaned)
        if array_match:
            return json.loads(array_match.group(0))
    except Exception as e:
        print(f"  ⚠️ LLM resource generation error: {e}")
    
    return []

def generate_roadmap(topic: str, learning_style: str = "Visual", difficulty: str = "beginner", use_search: bool = False):
    """
    Main function: Generate a comprehensive learning roadmap
    Two-step process:
    1. Break down topic into subtopics
    2. Find resources for each subtopic
    """
    
    # Step 1: Generate subtopics
    subtopics = generate_subtopics(topic, difficulty)
    
    # Step 2: Group subtopics into modules (3-4 subtopics per module)
    modules_per_roadmap = max(3, (len(subtopics) + 2) // 3)
    subtopics_per_module = max(1, len(subtopics) // modules_per_roadmap)
    
    modules = []
    for i in range(0, len(subtopics), subtopics_per_module):
        chunk = subtopics[i:i + subtopics_per_module]
        
        # Create module from subtopics
        module_topics = [st['name'] for st in chunk]
        module_title = f"Module {len(modules) + 1}: {chunk[0]['name']}"
        if len(chunk) > 1:
            module_title = f"Module {len(modules) + 1}: {chunk[0]['name']} & More"
        
        module = {
            "title": module_title,
            "description": chunk[0]['description'],
            "topics": module_topics,
            "subtopics": chunk,
            "resources": []
        }
        
        # Step 3: Find resources for each subtopic in this module
        print(f"\n📚 {module['title']}")
        all_resources = []
        
        for subtopic in chunk:
            resources = find_resources_for_subtopic(subtopic, topic, difficulty, use_search)
            all_resources.extend(resources)
        
        # Step 4: Rank and deduplicate resources
        if all_resources:
            try:
                ranker = SmartResourceRanker()
                ranker.add_resources(all_resources)
                
                query = f"{topic} " + " ".join(module_topics[:2])
                diff_score = 0.3 if difficulty == "beginner" else 0.6 if difficulty == "intermediate" else 0.9
                
                ranked = ranker.rank_for_topic(query, learning_style, diff_score)
                # Take top 5 resources per module
                module["resources"] = ranked[:5]
                print(f"  ✅ Found {len(module['resources'])} resources")
            except Exception as e:
                print(f"  ⚠️ Ranking error: {e}")
                module["resources"] = all_resources[:5]
        
        modules.append(module)
    
    roadmap_data = {
        "title": f"Learn {topic}",
        "description": f"A comprehensive {difficulty}-level roadmap for mastering {topic}",
        "modules": modules
    }
    
    print(f"\n🎉 Roadmap complete: {len(modules)} modules, {sum(len(m['resources']) for m in modules)} resources")
    return roadmap_data
