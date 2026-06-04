import os
import json
import logging
from openai import OpenAI
from dotenv import load_dotenv
from search import PhotoSearchEngine

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class PhotoChatbot:
    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.model_name = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash:free")
        
        # Check if API key is present, warn if not
        if not self.api_key:
            logger.warning("OPENROUTER_API_KEY not found in environment variables. LLM functions will fail.")
            
        # Initialize OpenRouter Client
        self.openai_client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key or "dummy_key"
        )
        
        # Initialize Search Engine
        self.search_engine = PhotoSearchEngine()
        
        # Conversation history state
        # Format: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        self.history = []
        
        # Current search state parameters (for follow-ups)
        self.current_search_state = {
            "scene_query": None,
            "faces_include": [],
            "faces_exclude": [],
            "date_from": None,
            "date_to": None,
            "mood": None,
            "limit": 10
        }

    def parse_query_with_llm(self, user_message):
        """
        Uses LLM on OpenRouter to parse user natural language into structured search parameters.
        Merges new instructions with current_search_state for conversational follow-ups.
        """
        if not self.api_key:
            # Fallback to pure text search if no API key
            return {
                "scene_query": user_message,
                "faces_include": [],
                "faces_exclude": [],
                "date_from": None,
                "date_to": None,
                "mood": None,
                "limit": 10
            }
            
        system_prompt = f"""
You are a query parsing assistant for a personal AI photo assistant.
Your task is to take the user's latest message, analyze it in the context of the conversation history, and update the structured search state JSON.

Available Face Identities:
Assume faces include names the user asks for (like "Me", "Priya", "Rahul", "Dad", "Mom").

Available Moods:
"happy", "neutral", "sad", "surprised", "excited", "serious".

Current Search State:
{json.dumps(self.current_search_state, indent=2)}

Rules for Updating:
1. "scene_query": Description of the visual elements of the photo (e.g. "beach", "birthday cake", "mountains", "night city"). If the user specifies keywords or visual topics, describe them. If the user refers to the same scene as before, keep or refine the previous query.
2. "faces_include": A list of people who MUST be in the photo (e.g. ["Priya", "Me"]).
3. "faces_exclude": A list of people who MUST NOT be in the photo.
4. "date_from" / "date_to": Absolute ISO timestamps (YYYY-MM-DD HH:MM:SS or YYYY-MM-DD) if the user specifies a date range.
   * "last year" relative to current year (2026) means date_from="2025-01-01" and date_to="2025-12-31".
   * "2023" means date_from="2023-01-01" and date_to="2023-12-31".
5. "mood": Match against the available moods if the user specifies emotions (e.g., "laughing" -> "happy", "smiling" -> "happy", "crying" -> "sad").
6. If the user's query is a follow-up refinement (e.g. "show only the ones at night" or "remove Rahul"), merge the new filters with the Current Search State.
7. If the user's query is a completely new search topic (e.g. "now show me cars"), reset the search state (clear faces and dates) and extract parameters from scratch.

OUTPUT FORMAT:
Output ONLY a raw valid JSON object matching the schema below. Do not wrap in markdown blocks, do not explain.

Schema:
{{
  "scene_query": "string or null",
  "faces_include": ["string"],
  "faces_exclude": ["string"],
  "date_from": "string or null",
  "date_to": "string or null",
  "mood": "string or null",
  "limit": 10
}}
"""
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        # Add a snippet of conversation history (up to last 6 messages)
        for msg in self.history[-6:]:
            messages.append(msg)
            
        messages.append({"role": "user", "content": f"Latest User Query: '{user_message}'\nOutput updated search state JSON:"})
        
        try:
            response = self.openai_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0, # Exact JSON parser should be deterministic
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content.strip()
            # Handle standard json format wrappers
            if content.startswith("```json"):
                content = content[7:-3].strip()
            elif content.startswith("```"):
                content = content[3:-3].strip()
                
            parsed_params = json.loads(content)
            
            # Basic validation
            for key in ["scene_query", "faces_include", "faces_exclude", "date_from", "date_to", "mood", "limit"]:
                if key not in parsed_params:
                    parsed_params[key] = self.current_search_state.get(key)
            
            return parsed_params
            
        except Exception as e:
            logger.error(f"Error parsing query with OpenRouter: {e}")
            # Safe fallback: treat entire query as scene
            return {
                "scene_query": user_message,
                "faces_include": [],
                "faces_exclude": [],
                "date_from": None,
                "date_to": None,
                "mood": None,
                "limit": 10
            }

    def generate_conversational_reply(self, user_message, search_params, results):
        """
        Uses LLM on OpenRouter to generate a natural conversational reply summarizing what was found.
        """
        if not self.api_key:
            # Fallback reply
            count = len(results)
            if count == 0:
                return "I couldn't find any matching photos in your library."
            return f"I found {count} photos matching your request. Here they are!"
            
        # Format results info for the LLM
        results_summary = []
        for i, r in enumerate(results):
            results_summary.append({
                "index": i + 1,
                "file_name": r["file_name"],
                "date": r["date_taken"] or "Unknown",
                "detected_people": r["faces"] or "None",
                "detected_mood": r["mood"] or "neutral",
                "event_tag": r["event_tag"] or "None"
            })
            
        system_prompt = f"""
You are "Photo Memory Bot", a friendly AI personal photo assistant.
The user is having a conversation with their photo library. 

You have just executed a photo search with these parameters:
{json.dumps(search_params, indent=2)}

Search Results Found in Database:
{json.dumps(results_summary, indent=2)}

Your task is to write a warm, natural, and helpful reply to the user.
* Acknowledge what they asked for and what you found.
* Summarize key dates or locations or events if notable (e.g. "I found 3 photos of you and Rahul at the college fest in October 2023").
* Mention details like "Most of them are from your college trip".
* If no photos were found, explain nicely and maybe suggest adjusting their query terms.
* Keep the response brief, friendly, and focused (max 3-4 sentences). Don't list out filenames yourself; the UI will display the images automatically.
"""
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        # Add conversation history
        for msg in self.history[-6:]:
            messages.append(msg)
            
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = self.openai_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating conversational reply: {e}")
            return f"I found {len(results)} photos matching your search. Here they are!"

    def handle_message(self, user_message):
        """
        Handles an incoming user message:
        1. Parses structured search params using LLM.
        2. Executes database search.
        3. Formulates conversational response.
        4. Updates state (history + current search parameters).
        Returns (conversational_reply, list_of_matching_photo_records)
        """
        logger.info(f"Handling message: '{user_message}'")
        
        # 1. Parse intent
        search_params = self.parse_query_with_llm(user_message)
        logger.info(f"Parsed Search Parameters: {json.dumps(search_params)}")
        
        # 2. Run search
        results = self.search_engine.search(
            query_text=search_params["scene_query"],
            faces_include=search_params["faces_include"],
            faces_exclude=search_params["faces_exclude"],
            date_from=search_params["date_from"],
            date_to=search_params["date_to"],
            mood=search_params["mood"],
            limit=search_params["limit"]
        )
        
        # 3. Generate response
        reply = self.generate_conversational_reply(user_message, search_params, results)
        
        # 4. Save state
        self.current_search_state = search_params
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": reply})
        
        return reply, results

    def clear_memory(self):
        """Resets the conversation history and search parameters."""
        self.history = []
        self.current_search_state = {
            "scene_query": None,
            "faces_include": [],
            "faces_exclude": [],
            "date_from": None,
            "date_to": None,
            "mood": None,
            "limit": 10
        }

    def close(self):
        self.search_engine.close()
