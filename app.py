from flask import Flask, render_template, request, jsonify, session
from rag_system import RAGSystem
from database import VectorDB
from config import Config
import json
from datetime import datetime

# Validate configuration before starting
try:
    Config.validate_config()
except Exception as e:
    print(f"Configuration error: {e}")
    print("Please check your .env file")
    exit(1)

app = Flask(__name__)
app.config.from_object(Config)
app.secret_key = Config.SECRET_KEY

# Initialize systems
try:
    rag_system = RAGSystem()
    vector_db = VectorDB()
    print("✓ Systems initialized successfully")
except Exception as e:
    print(f"Error initializing systems: {e}")
    rag_system = None
    vector_db = None

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

@app.route('/chat')
def chat_interface():
    return render_template('chat.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    if not rag_system:
        return jsonify({
            "response": "System is not properly initialized. Please check the server logs.",
            "needs_human": True,
            "sources": []
        }), 500
    
    data = request.json
    user_message = data.get('message', '')
    channel = data.get('channel', 'chat')
    
    if not user_message:
        return jsonify({"error": "Message is required"}), 400
    
    # Get conversation history from session
    if 'conversation_history' not in session:
        session['conversation_history'] = []
    
    try:
        # Generate AI response
        result = rag_system.generate_response(
            user_message, 
            session['conversation_history'], 
            channel
        )
        
        # Update conversation history
        session['conversation_history'].extend([
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": result["response"]}
        ])
        
        # Keep only last 10 messages to manage context length
        if len(session['conversation_history']) > 10:
            session['conversation_history'] = session['conversation_history'][-10:]
        
        return jsonify({
            "response": result["response"],
            "needs_human": result["needs_human"],
            "sources": result["sources"]
        })
    except Exception as e:
        return jsonify({
            "response": "I apologize, but I'm experiencing technical difficulties. Please try again or contact human support.",
            "needs_human": True,
            "sources": []
        }), 500

@app.route('/api/knowledge/add', methods=['POST'])
def add_knowledge():
    if not rag_system:
        return jsonify({"error": "System not initialized"}), 500
        
    data = request.json
    text = data.get('text')
    metadata = data.get('metadata', {})
    
    if not text:
        return jsonify({"error": "Text is required"}), 400
    
    try:
        doc_id = rag_system.add_to_knowledge_base(text, metadata)
        return jsonify({
            "success": True,
            "document_id": doc_id,
            "message": "Document added to knowledge base"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/knowledge/search', methods=['POST'])
def search_knowledge():
    if not vector_db:
        return jsonify({"error": "System not initialized"}), 500
        
    data = request.json
    query = data.get('query', '')
    
    try:
        results = vector_db.search(query)
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/support/human', methods=['POST'])
def escalate_to_human():
    data = request.json
    user_message = data.get('message', '')
    conversation_history = session.get('conversation_history', [])
    
    # In a real implementation, this would create a ticket in Zendesk/Salesforce
    return jsonify({
        "success": True,
        "message": "Support ticket created. A human agent will contact you shortly.",
        "ticket_id": f"TICKET-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    })

@app.route('/api/init', methods=['POST'])
def initialize_system():
    """Initialize with sample data"""
    try:
        vector_db.add_sample_data()
        return jsonify({
            "success": True,
            "message": "System initialized with sample data"
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    status = {
        "flask": "running",
        "rag_system": "initialized" if rag_system else "error",
        "vector_db": "initialized" if vector_db else "error",
        "groq_api": "configured" if Config.GROQ_API_KEY else "missing",
        "qdrant": "configured" if Config.QDRANT_URL else "missing"
    }
    return jsonify(status)

if __name__ == '__main__':
    print("Starting AI Customer Support Co-Pilot...")
    print(f"Groq API Key present: {'Yes' if Config.GROQ_API_KEY else 'No'}")
    print(f"Qdrant URL present: {'Yes' if Config.QDRANT_URL else 'No'}")
    print(f"Qdrant API Key present: {'Yes' if Config.QDRANT_API_KEY else 'No'}")
    
    app.run(debug=True, host='0.0.0.0', port=5000)