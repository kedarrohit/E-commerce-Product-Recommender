import os
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # Database Configuration
    database_url: str = "sqlite:///./recommender.db"
    
    # LLM Configuration
    llm_provider: str = "rule-based"  # Changed to rule-based by default
    openai_api_key: Optional[str] = None
    huggingface_api_key: Optional[str] = None
    
    # OpenAI Settings
    openai_model: str = "gpt-3.5-turbo"
    openai_temperature: float = 0.7
    openai_max_tokens: int = 150
    
    # Hugging Face Settings
    huggingface_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    huggingface_temperature: float = 0.7
    huggingface_max_tokens: int = 150
    
    # Fallback to rule-based if no API keys
    use_rule_based_fallback: bool = True
    
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = True
    
    # Recommendation Settings
    default_recommendations: int = 10
    max_recommendations: int = 50
    min_recommendations: int = 1
    
    # Model Training Settings
    cf_factors: int = 50
    cf_regularization: float = 0.01
    cf_iterations: int = 20
    
    # Content-Based Settings
    tfidf_max_features: int = 1000
    tfidf_ngram_range: tuple = (1, 2)
    
    # Hybrid Model Weights
    cf_weight: float = 0.6
    content_weight: float = 0.4
    
    # Security Settings
    secret_key: str = "your-secret-key-change-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    
    # Logging
    log_level: str = "INFO"
    log_file: str = "logs/recommender.log"
    
    # Performance
    workers: int = 4
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

# Create settings instance
settings = Settings()

# Create necessary directories
def create_directories():
    """Create necessary directories for the application"""
    directories = ["models", "data", "logs"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

# Initialize directories on import
create_directories()