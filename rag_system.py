import groq
from config import Config
from database import VectorDB
import json
import traceback

class RAGSystem:
    def __init__(self):
        try:
            print(f"Initializing Groq client with API key: {Config.GROQ_API_KEY[:10]}..." if Config.GROQ_API_KEY else "No Groq API key found")
            self.client = groq.Groq(api_key=Config.GROQ_API_KEY)
            self.vector_db = VectorDB()
            self.model = Config.GROQ_MODEL
            print("✓ RAG System initialized successfully")
        except Exception as e:
            print(f"✗ Error initializing RAG System: {e}")
            traceback.print_exc()
            self.client = None
            self.vector_db = None
    
    def generate_response(self, user_query, conversation_history=None, channel="chat"):
        # Check if system is properly initialized
        if not self.client:
            return {
                "response": "System initialization failed. Please check API keys and configuration.",
                "sources": [],
                "needs_human": True
            }
        
        try:
            # Retrieve relevant context
            search_results = self.vector_db.search(user_query)
            context = "\n\n".join([result["text"] for result in search_results])
            
            # Build system prompt based on channel and context
            system_prompt = self._build_system_prompt(channel, context)
            
            # Build messages for chat completion
            messages = [{"role": "system", "content": system_prompt}]
            
            # Add conversation history if available
            if conversation_history:
                messages.extend(conversation_history)
            
            # Add current user query
            messages.append({"role": "user", "content": user_query})
            
            print(f"Sending request to Groq API with model: {self.model}")
            
            # Generate response using Groq
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=1024
            )
            
            print("✓ Successfully received response from Groq API")
            
            return {
                "response": response.choices[0].message.content,
                "sources": search_results,
                "needs_human": self._check_human_escalation(user_query, response.choices[0].message.content)
            }
            
        except Exception as e:
            print(f"✗ Error in generate_response: {e}")
            traceback.print_exc()
            return {
                "response": "I apologize, but I'm experiencing technical difficulties. Please try again or contact human support.",
                "sources": [],
                "needs_human": True
            }
    
    def _build_system_prompt(self, channel, context):
        return f"""You are an AI Customer Support Co-Pilot. Provide helpful, accurate, and friendly support.

CONTEXT FROM KNOWLEDGE BASE:
{context}

CHANNEL: {channel.upper()}

GUIDELINES:
- Be concise but thorough
- Use the provided context to answer questions accurately
- If you don't know something based on the context, admit it and suggest contacting human support
- Maintain a professional but friendly tone
- For complex issues, offer to escalate to human support
- Always be honest about limitations

RESPONSE FORMAT:
- Provide clear, actionable answers
- Use bullet points for multiple steps
- Keep responses appropriate for the channel (shorter for chat/WhatsApp)"""
    
    def _check_human_escalation(self, query, response):
        # Simple heuristic to determine if human escalation is needed
        escalation_keywords = [
            'escalate', 'human', 'manager', 'supervisor', 'complaint',
            'angry', 'frustrated', 'not working', 'broken', 'refund'
        ]
        
        query_lower = query.lower()
        if any(keyword in query_lower for keyword in escalation_keywords):
            return True
        
        # If confidence is low in the response
        if "I don't know" in response or "contact support" in response:
            return True
            
        return False
    
    def add_to_knowledge_base(self, text, metadata=None):
        """Add new information to the knowledge base"""
        import uuid
        doc_id = str(uuid.uuid4())
        self.vector_db.add_document(doc_id, text, metadata)
        return doc_id