import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Qdrant Cloud Configuration
    QDRANT_URL = os.getenv('QDRANT_URL')
    QDRANT_API_KEY = os.getenv('QDRANT_API_KEY')
    COLLECTION_NAME = "organization_policy_data"
    
    # Groq API Configuration - UPDATED MODELS
    GROQ_API_KEY = os.getenv('GROQ_API_KEY')
    GROQ_MODEL = "llama-3.3-70b-versatile"  
    
    # Alternative models you can use:
    # "llama-3.1-8b-instant" - Fast, good for chat
    # "llama-3.1-70b-versatile" - Powerful, slightly slower
    # "mixtral-8x7b-32768" - Alternative model
    
    # Flask Configuration
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key')
    
    # Support Channels
    SUPPORT_CHANNELS = ['email', 'chat', 'whatsapp', 'crm']
    
    @classmethod
    def validate_config(cls):
        """Validate that all required environment variables are set"""
        required_vars = ['QDRANT_URL', 'QDRANT_API_KEY', 'GROQ_API_KEY']
        missing_vars = []
        
        for var in required_vars:
            if not getattr(cls, var):
                missing_vars.append(var)
        
        if missing_vars:
            raise Exception(f"Missing required environment variables: {', '.join(missing_vars)}")
        
        print("✓ Configuration validated successfully")
        print(f"✓ Using Groq Model: {cls.GROQ_MODEL}")
        print(f"✓ Qdrant URL: {cls.QDRANT_URL[:20]}..." if cls.QDRANT_URL else "✗ Qdrant URL: Missing")