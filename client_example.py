#!/usr/bin/env python3
"""
Example client for the LLM-Powered Recommender System API
This script demonstrates how to interact with the API endpoints
"""

import requests
import json
import time
from typing import List, Dict, Any

class RecommenderClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def health_check(self) -> Dict[str, Any]:
        """Check if the API is healthy"""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def get_recommendations(self, user_id: int, n_recommendations: int = 10) -> List[Dict[str, Any]]:
        """Get personalized recommendations for a user"""
        response = self.session.get(
            f"{self.base_url}/recommend/{user_id}",
            params={"n_recommendations": n_recommendations}
        )
        response.raise_for_status()
        return response.json()
    
    def get_similar_products(self, product_id: int, n_similar: int = 5) -> List[Dict[str, Any]]:
        """Get products similar to a given product"""
        response = self.session.get(
            f"{self.base_url}/similar/{product_id}",
            params={"n_similar": n_similar}
        )
        response.raise_for_status()
        return response.json()
    
    def record_interaction(self, user_id: int, product_id: int, interaction_type: str, 
                          rating: float = None, session_id: str = None) -> Dict[str, Any]:
        """Record a user interaction"""
        data = {
            "user_id": user_id,
            "product_id": product_id,
            "interaction_type": interaction_type
        }
        
        if rating is not None:
            data["rating"] = rating
        if session_id is not None:
            data["session_id"] = session_id
        
        response = self.session.post(f"{self.base_url}/interaction", json=data)
        response.raise_for_status()
        return response.json()
    
    def get_user_profile(self, user_id: int) -> Dict[str, Any]:
        """Get user profile information"""
        response = self.session.get(f"{self.base_url}/user/{user_id}")
        response.raise_for_status()
        return response.json()
    
    def get_product(self, product_id: int) -> Dict[str, Any]:
        """Get product details"""
        response = self.session.get(f"{self.base_url}/product/{product_id}")
        response.raise_for_status()
        return response.json()
    
    def search_products(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Search for products"""
        response = self.session.get(
            f"{self.base_url}/products/search",
            params={"q": query, "limit": limit}
        )
        response.raise_for_status()
        return response.json()
    
    def get_products_by_category(self, category: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get products by category"""
        response = self.session.get(
            f"{self.base_url}/products/category/{category}",
            params={"limit": limit}
        )
        response.raise_for_status()
        return response.json()
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        response = self.session.get(f"{self.base_url}/stats")
        response.raise_for_status()
        return response.json()

def demonstrate_api():
    """Demonstrate the API functionality"""
    print("🎯 LLM-Powered Recommender System - API Demo")
    print("=" * 50)
    
    # Initialize client
    client = RecommenderClient()
    
    try:
        # Health check
        print("1. Health Check")
        health = client.health_check()
        print(f"   Status: {health['status']}")
        print(f"   Model Trained: {health['model_trained']}")
        print(f"   LLM Loaded: {health['llm_loaded']}")
        print()
        
        # System stats
        print("2. System Statistics")
        stats = client.get_system_stats()
        print(f"   Total Products: {stats['total_products']}")
        print(f"   Total Users: {stats['total_users']}")
        print(f"   Total Interactions: {stats['total_interactions']}")
        print()
        
        # Get user profile
        print("3. User Profile (User ID: 1)")
        user_profile = client.get_user_profile(1)
        print(f"   Username: {user_profile['username']}")
        print(f"   Email: {user_profile['email']}")
        print(f"   Age: {user_profile['age']}")
        print(f"   Gender: {user_profile['gender']}")
        print(f"   Location: {user_profile['location']}")
        print()
        
        # Search products
        print("4. Search Products (query: 'smartphone')")
        search_results = client.search_products("smartphone", limit=3)
        for i, product in enumerate(search_results, 1):
            print(f"   {i}. {product['name']} - ${product['price']} ({product['brand']})")
        print()
        
        # Get products by category
        print("5. Products by Category (Electronics)")
        category_products = client.get_products_by_category("Electronics", limit=3)
        for i, product in enumerate(category_products, 1):
            print(f"   {i}. {product['name']} - ${product['price']} ({product['brand']})")
        print()
        
        # Record some interactions
        print("6. Recording User Interactions")
        interactions = [
            (1, 1, "view"),
            (1, 2, "click"),
            (1, 3, "purchase", 4.5),
            (1, 4, "rating", 5.0)
        ]
        
        for interaction in interactions:
            if len(interaction) == 3:
                user_id, product_id, interaction_type = interaction
                result = client.record_interaction(user_id, product_id, interaction_type)
            else:
                user_id, product_id, interaction_type, rating = interaction
                result = client.record_interaction(user_id, product_id, interaction_type, rating)
            print(f"   Recorded {interaction_type} for user {user_id}, product {product_id}")
        print()
        
        # Get recommendations
        print("7. Personalized Recommendations (User ID: 1)")
        try:
            recommendations = client.get_recommendations(1, n_recommendations=5)
            for i, rec in enumerate(recommendations, 1):
                print(f"   {i}. {rec['product_name']} - ${rec['price']} (Score: {rec['score']:.3f})")
                print(f"      Explanation: {rec['explanation']}")
                print()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 503:
                print("   Model not trained yet. Please wait for training to complete.")
            else:
                raise
        
        # Get similar products
        print("8. Similar Products (Product ID: 1)")
        try:
            similar_products = client.get_similar_products(1, n_similar=3)
            for i, product in enumerate(similar_products, 1):
                print(f"   {i}. {product['product_name']} - ${product['price']} (Score: {product['score']:.3f})")
                print(f"      Explanation: {product['explanation']}")
                print()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 503:
                print("   Model not trained yet. Please wait for training to complete.")
            else:
                raise
        
        print("✅ API demonstration completed successfully!")
        
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to the API server.")
        print("   Make sure the server is running: python main.py")
    except requests.exceptions.HTTPError as e:
        print(f"❌ HTTP Error: {e}")
        print(f"   Response: {e.response.text}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

def interactive_demo():
    """Interactive demo where user can explore the API"""
    print("🎮 Interactive API Demo")
    print("=" * 30)
    
    client = RecommenderClient()
    
    while True:
        print("\nChoose an option:")
        print("1. Get recommendations for a user")
        print("2. Search products")
        print("3. Get similar products")
        print("4. Record an interaction")
        print("5. Get user profile")
        print("6. Get product details")
        print("7. System statistics")
        print("8. Exit")
        
        choice = input("\nEnter your choice (1-8): ").strip()
        
        try:
            if choice == "1":
                user_id = int(input("Enter user ID: "))
                n_recs = int(input("Number of recommendations (default 5): ") or "5")
                recommendations = client.get_recommendations(user_id, n_recs)
                print(f"\nRecommendations for user {user_id}:")
                for i, rec in enumerate(recommendations, 1):
                    print(f"{i}. {rec['product_name']} - ${rec['price']}")
                    print(f"   Explanation: {rec['explanation']}")
            
            elif choice == "2":
                query = input("Enter search query: ")
                results = client.search_products(query, limit=10)
                print(f"\nSearch results for '{query}':")
                for i, product in enumerate(results, 1):
                    print(f"{i}. {product['name']} - ${product['price']} ({product['brand']})")
            
            elif choice == "3":
                product_id = int(input("Enter product ID: "))
                similar = client.get_similar_products(product_id, 5)
                print(f"\nSimilar products to product {product_id}:")
                for i, product in enumerate(similar, 1):
                    print(f"{i}. {product['product_name']} - ${product['price']}")
                    print(f"   Explanation: {product['explanation']}")
            
            elif choice == "4":
                user_id = int(input("Enter user ID: "))
                product_id = int(input("Enter product ID: "))
                interaction_type = input("Interaction type (view/click/purchase/rating): ")
                rating = None
                if interaction_type == "rating":
                    rating = float(input("Rating (1-5): "))
                result = client.record_interaction(user_id, product_id, interaction_type, rating)
                print(f"✅ {result['message']}")
            
            elif choice == "5":
                user_id = int(input("Enter user ID: "))
                profile = client.get_user_profile(user_id)
                print(f"\nUser Profile:")
                print(f"Username: {profile['username']}")
                print(f"Email: {profile['email']}")
                print(f"Age: {profile['age']}")
                print(f"Gender: {profile['gender']}")
                print(f"Location: {profile['location']}")
            
            elif choice == "6":
                product_id = int(input("Enter product ID: "))
                product = client.get_product(product_id)
                print(f"\nProduct Details:")
                print(f"Name: {product['name']}")
                print(f"Description: {product['description']}")
                print(f"Category: {product['category']}")
                print(f"Brand: {product['brand']}")
                print(f"Price: ${product['price']}")
                print(f"Rating: {product['rating']}/5")
            
            elif choice == "7":
                stats = client.get_system_stats()
                print(f"\nSystem Statistics:")
                print(f"Total Products: {stats['total_products']}")
                print(f"Total Users: {stats['total_users']}")
                print(f"Total Interactions: {stats['total_interactions']}")
                print(f"Model Trained: {stats['model_trained']}")
                print(f"LLM Loaded: {stats['llm_loaded']}")
            
            elif choice == "8":
                print("👋 Goodbye!")
                break
            
            else:
                print("❌ Invalid choice. Please try again.")
        
        except ValueError:
            print("❌ Invalid input. Please enter a valid number.")
        except requests.exceptions.HTTPError as e:
            print(f"❌ Error: {e.response.status_code} - {e.response.text}")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        interactive_demo()
    else:
        demonstrate_api()
