import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import json
from database import Product, User, UserInteraction, SessionLocal
import pickle
import os

class HybridRecommender:
    """
    Alternative recommender using only scikit-learn (no implicit library)
    Uses TruncatedSVD (SVD) for collaborative filtering instead of ALS
    """
    def __init__(self):
        self.cf_model = None  # TruncatedSVD model
        self.user_item_matrix = None
        self.user_factors = None
        self.item_factors = None
        self.tfidf_vectorizer = None
        self.product_tfidf = None
        self.product_features = None
        self.user_features = None
        self.product_embeddings = None
        self.is_trained = False
        self.user_id_map = {}
        self.product_id_map = {}
        self.id_to_user = {}
        self.id_to_product = {}
        
    def prepare_data(self, db_session):
        """Prepare data for training the recommendation models"""
        print("Preparing data for training...")
        
        # Get all interactions
        interactions = db_session.query(UserInteraction).all()
        
        if not interactions:
            print("Warning: No interactions found in database")
            return False
        
        # Create user-item interaction matrix
        user_ids = [i.user_id for i in interactions]
        product_ids = [i.product_id for i in interactions]
        
        # Create mapping for user and product IDs
        unique_users = sorted(list(set(user_ids)))
        unique_products = sorted(list(set(product_ids)))
        
        self.user_id_map = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.product_id_map = {product_id: idx for idx, product_id in enumerate(unique_products)}
        self.id_to_user = {idx: user_id for user_id, idx in self.user_id_map.items()}
        self.id_to_product = {idx: product_id for product_id, idx in self.product_id_map.items()}
        
        # Create interaction matrix
        user_indices = [self.user_id_map[uid] for uid in user_ids]
        product_indices = [self.product_id_map[pid] for pid in product_ids]
        
        # Weight interactions by type
        weights = []
        for interaction in interactions:
            if interaction.interaction_type == "purchase":
                weights.append(3.0)
            elif interaction.interaction_type == "rating" and interaction.rating:
                weights.append(interaction.rating)
            elif interaction.interaction_type == "click":
                weights.append(1.5)
            else:  # view
                weights.append(1.0)
        
        self.user_item_matrix = csr_matrix(
            (weights, (user_indices, product_indices)),
            shape=(len(unique_users), len(unique_products))
        )
        
        # Prepare product features for content-based filtering
        products = db_session.query(Product).all()
        self.product_features = {}
        
        for product in products:
            if product.id in self.product_id_map:
                # Combine text features
                text_features = f"{product.name} {product.description} {product.category} {product.subcategory} {product.brand}"
                if product.tags:
                    try:
                        tags = json.loads(product.tags)
                        text_features += " " + " ".join(tags)
                    except json.JSONDecodeError:
                        pass
                
                self.product_features[product.id] = {
                    'text': text_features,
                    'category': product.category,
                    'subcategory': product.subcategory,
                    'brand': product.brand,
                    'price': product.price,
                    'rating': product.rating
                }
        
        # Prepare user features
        users = db_session.query(User).all()
        self.user_features = {}
        
        for user in users:
            if user.id in self.user_id_map:
                try:
                    preferences = json.loads(user.preferences) if user.preferences else {}
                except json.JSONDecodeError:
                    preferences = {}
                    
                self.user_features[user.id] = {
                    'age': user.age,
                    'gender': user.gender,
                    'location': user.location,
                    'preferences': preferences
                }
        
        print(f"Data prepared: {len(unique_users)} users, {len(unique_products)} products")
        return True
    
    def train_collaborative_filtering(self):
        """Train collaborative filtering model using TruncatedSVD"""
        print("Training collaborative filtering model with TruncatedSVD...")
        
        # Use TruncatedSVD for matrix factorization
        n_components = min(50, min(self.user_item_matrix.shape) - 1)
        
        self.cf_model = TruncatedSVD(
            n_components=n_components,
            random_state=42,
            n_iter=20
        )
        
        # Fit the model and transform user-item matrix
        self.user_factors = self.cf_model.fit_transform(self.user_item_matrix)
        self.item_factors = self.cf_model.components_.T
        
        print("Collaborative filtering model trained successfully!")
    
    def train_content_based(self):
        """Train content-based filtering model"""
        print("Training content-based model...")
        
        if not self.product_features:
            print("Warning: No product features available")
            return
        
        # Prepare text data for TF-IDF
        product_texts = []
        product_ids_list = []
        
        for product_id, features in self.product_features.items():
            product_texts.append(features['text'])
            product_ids_list.append(product_id)
        
        if not product_texts:
            print("Warning: No product texts available for training")
            return
        
        # Train TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(product_texts)
        
        # Build TF-IDF matrix for product texts
        self.product_tfidf = tfidf_matrix
        
        # Store product embeddings as numpy array for saving
        self.product_embeddings = tfidf_matrix.toarray()
        
        print("Content-based model trained successfully!")
    
    def train(self, db_session):
        """Train both collaborative filtering and content-based models"""
        success = self.prepare_data(db_session)
        if not success:
            print("Failed to prepare data for training")
            return
            
        self.train_collaborative_filtering()
        self.train_content_based()
        self.is_trained = True
        
        # Save the trained model
        self.save_model()
    
    def get_cf_recommendations(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Get recommendations using collaborative filtering"""
        if not self.is_trained or user_id not in self.user_id_map:
            return []
        
        # Check if required data is available
        if self.user_factors is None or self.item_factors is None or self.user_item_matrix is None:
            print("Warning: CF model not properly initialized")
            return []
        
        user_idx = self.user_id_map[user_id]
        
        try:
            # Get user factors
            user_factor = self.user_factors[user_idx]
            
            # Compute scores for all items
            scores = np.dot(user_factor, self.item_factors.T)
            
            # Get items user hasn't interacted with
            user_interactions = self.user_item_matrix[user_idx].toarray().flatten()
            interacted_items = np.where(user_interactions > 0)[0]
            
            # Set scores of interacted items to negative infinity
            scores[interacted_items] = -np.inf
            
            # Get top N recommendations
            top_indices = np.argsort(scores)[::-1][:n_recommendations * 2]
            
            # Convert to product IDs and scores
            results = []
            for idx in top_indices:
                if scores[idx] > -np.inf:
                    product_id = self.id_to_product[idx]
                    results.append((product_id, float(scores[idx])))
            
            return results
        except Exception as e:
            print(f"Error generating CF recommendations: {e}")
            return []
    
    def get_content_recommendations(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Get recommendations using content-based filtering"""
        if not self.is_trained or user_id not in self.user_features:
            return []
        
        user_features = self.user_features[user_id]
        user_preferences = user_features.get('preferences', {})
        favorite_categories = user_preferences.get('favorite_categories', [])
        
        # Calculate similarity scores for all products
        similarities = []
        
        for product_id, features in self.product_features.items():
            if product_id not in self.product_id_map:
                continue
                
            score = 0.0
            
            # Category preference score
            if features['category'] in favorite_categories:
                score += 0.4
            
            # Brand preference
            user_brands = user_preferences.get('brands', [])
            if user_brands and features['brand'] in user_brands:
                score += 0.3
            
            # Price preference
            price_range = user_preferences.get('price_range', {'min': 0, 'max': 1000})
            if price_range['min'] <= features['price'] <= price_range['max']:
                score += 0.2
            
            # Rating score
            if features['rating'] > 0:
                score += features['rating'] * 0.1
            
            similarities.append((product_id, score))
        
        # Sort by score and return top recommendations
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:n_recommendations * 2]
    
    def get_hybrid_recommendations(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Get hybrid recommendations combining CF and content-based"""
        if not self.is_trained:
            return []
        
        # Get recommendations from both models
        cf_recs = self.get_cf_recommendations(user_id, n_recommendations)
        content_recs = self.get_content_recommendations(user_id, n_recommendations)
        
        # Combine scores
        combined_scores = {}
        
        # Add CF scores
        for product_id, score in cf_recs:
            combined_scores[product_id] = score * 0.6  # CF weight
        
        # Add content-based scores
        for product_id, score in content_recs:
            if product_id in combined_scores:
                combined_scores[product_id] += score * 0.4  # Content weight
            else:
                combined_scores[product_id] = score * 0.4
        
        # Sort by combined score
        sorted_recommendations = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_recommendations[:n_recommendations]
    
    def get_similar_products(self, product_id: int, n_similar: int = 5) -> List[Tuple[int, float]]:
        """Get products similar to a given product"""
        if not self.is_trained or product_id not in self.product_id_map:
            return []
        
        product_idx = self.product_id_map[product_id]
        
        try:
            # Get product factors
            product_factor = self.item_factors[product_idx]
            
            # Compute similarity with all other products
            similarities = np.dot(self.item_factors, product_factor)
            
            # Get top N similar products (excluding the product itself)
            top_indices = np.argsort(similarities)[::-1][1:n_similar + 1]
            
            results = []
            for idx in top_indices:
                similar_product_id = self.id_to_product[idx]
                results.append((similar_product_id, float(similarities[idx])))
            
            return results
        except Exception as e:
            print(f"Error finding similar products: {e}")
            return []
    
    def save_model(self):
        """Save the trained model to disk"""
        model_dir = "models"
        os.makedirs(model_dir, exist_ok=True)
        
        try:
            # Save collaborative filtering model
            if self.cf_model:
                with open(f"{model_dir}/cf_model.pkl", "wb") as f:
                    pickle.dump(self.cf_model, f)
            
            # Save user and item factors
            if self.user_factors is not None:
                np.save(f"{model_dir}/user_factors.npy", self.user_factors)
            if self.item_factors is not None:
                np.save(f"{model_dir}/item_factors.npy", self.item_factors)
            
            # Save mappings
            with open(f"{model_dir}/mappings.pkl", "wb") as f:
                pickle.dump({
                    'user_id_map': self.user_id_map,
                    'product_id_map': self.product_id_map,
                    'id_to_user': self.id_to_user,
                    'id_to_product': self.id_to_product
                }, f)
            
            # Save TF-IDF vectorizer
            if self.tfidf_vectorizer:
                with open(f"{model_dir}/tfidf_vectorizer.pkl", "wb") as f:
                    pickle.dump(self.tfidf_vectorizer, f)
            
            # Save product features
            if self.product_features:
                with open(f"{model_dir}/product_features.pkl", "wb") as f:
                    pickle.dump(self.product_features, f)
            
            # Save user features
            if self.user_features:
                with open(f"{model_dir}/user_features.pkl", "wb") as f:
                    pickle.dump(self.user_features, f)
            
            # Save product embeddings
            if self.product_embeddings is not None:
                np.save(f"{model_dir}/product_embeddings.npy", self.product_embeddings)
            
            print("Model saved successfully!")
        except Exception as e:
            print(f"Error saving model: {e}")
    
    def load_model(self):
        """Load the trained model from disk"""
        model_dir = "models"
        
        try:
            # Load collaborative filtering model
            with open(f"{model_dir}/cf_model.pkl", "rb") as f:
                self.cf_model = pickle.load(f)
            
            # Load user and item factors
            self.user_factors = np.load(f"{model_dir}/user_factors.npy")
            self.item_factors = np.load(f"{model_dir}/item_factors.npy")
            
            # Load mappings
            with open(f"{model_dir}/mappings.pkl", "rb") as f:
                mappings = pickle.load(f)
                self.user_id_map = mappings['user_id_map']
                self.product_id_map = mappings['product_id_map']
                self.id_to_user = mappings['id_to_user']
                self.id_to_product = mappings['id_to_product']
            
            # Load TF-IDF vectorizer
            with open(f"{model_dir}/tfidf_vectorizer.pkl", "rb") as f:
                self.tfidf_vectorizer = pickle.load(f)
            
            # Load product features
            with open(f"{model_dir}/product_features.pkl", "rb") as f:
                self.product_features = pickle.load(f)
            
            # Load user features
            with open(f"{model_dir}/user_features.pkl", "rb") as f:
                self.user_features = pickle.load(f)
            
            # Load product embeddings
            embeddings_path = f"{model_dir}/product_embeddings.npy"
            if os.path.exists(embeddings_path):
                self.product_embeddings = np.load(embeddings_path)
            
            # Reconstruct user_item_matrix for filtering already-seen items
            # This is optional but helpful for get_cf_recommendations
            if hasattr(self, 'user_id_map') and hasattr(self, 'product_id_map'):
                # We'll need to reload interactions to rebuild this
                # For now, we'll set it to None and handle in get_cf_recommendations
                self.user_item_matrix = None
            
            self.is_trained = True
            print("Model loaded successfully!")
            
        except FileNotFoundError as e:
            print(f"No saved model found: {e}")
            self.is_trained = False
        except Exception as e:
            print(f"Error loading model: {e}")
            self.is_trained = False