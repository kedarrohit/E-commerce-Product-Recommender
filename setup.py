#!/usr/bin/env python3
"""
Setup script for LLM-Powered Recommender System
This script will initialize the database, generate sample data, and train the model
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed!")
        print(f"Error: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 9):
        print("❌ Python 3.9 or higher is required!")
        print(f"Current version: {sys.version}")
        return False
    print(f"✅ Python version {sys.version.split()[0]} is compatible!")
    return True

def install_dependencies():
    """Install required dependencies"""
    print("📦 Installing dependencies...")
    return run_command("pip install -r requirements.txt", "Installing Python packages")

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    directories = ["models", "data", "logs"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def initialize_database():
    """Initialize the database and generate sample data"""
    print("🗄️ Initializing database...")
    try:
        from database import create_tables
        from data_generator import populate_database
        
        create_tables()
        print("✅ Database tables created!")
        
        populate_database()
        print("✅ Sample data generated!")
        return True
    except Exception as e:
        print(f"❌ Database initialization failed: {e}")
        return False

def train_model():
    """Train the recommendation model"""
    print("🤖 Training recommendation model...")
    try:
        from database import SessionLocal
        from recommender import HybridRecommender
        
        db = SessionLocal()
        recommender = HybridRecommender()
        recommender.train(db)
        db.close()
        
        print("✅ Model training completed!")
        return True
    except Exception as e:
        print(f"❌ Model training failed: {e}")
        return False

def run_tests():
    """Run the test suite"""
    print("🧪 Running tests...")
    return run_command("python -m pytest test_recommender.py -v", "Running test suite")

def start_server():
    """Start the development server"""
    print("🚀 Starting development server...")
    print("The API will be available at: http://localhost:8000")
    print("API documentation: http://localhost:8000/docs")
    print("Press Ctrl+C to stop the server")
    
    try:
        from main import app
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
    except KeyboardInterrupt:
        print("\n👋 Server stopped!")
    except Exception as e:
        print(f"❌ Server failed to start: {e}")

def main():
    """Main setup function"""
    print("🎯 LLM-Powered Recommender System Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Setup failed at dependency installation!")
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Initialize database
    if not initialize_database():
        print("❌ Setup failed at database initialization!")
        sys.exit(1)
    
    # Train model
    if not train_model():
        print("❌ Setup failed at model training!")
        sys.exit(1)
    
    # Run tests
    if not run_tests():
        print("⚠️ Tests failed, but continuing with setup...")
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Start the server: python main.py")
    print("2. Visit http://localhost:8000/docs for API documentation")
    print("3. Try the API endpoints with the sample data")
    
    # Ask if user wants to start the server
    response = input("\nWould you like to start the server now? (y/n): ").lower().strip()
    if response in ['y', 'yes']:
        start_server()

if __name__ == "__main__":
    main()
