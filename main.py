from fastapi import FastAPI, Depends, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import List, Optional
import os
import json
import time
import traceback
from datetime import datetime
from contextlib import asynccontextmanager

from database import get_db, Product, User, UserInteraction, create_tables
from recommender import HybridRecommender
from llm_explainer import LLMExplainer
from config import settings
from pydantic import BaseModel
from data_generator import populate_database

# Initialize global variables
recommender = HybridRecommender()
explainer = LLMExplainer()

# Startup/Shutdown lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup code
    print("Starting up LLM-Powered Recommender System...")
    
    # Create database tables
    create_tables()
    
    # Check if database has data
    db = next(get_db())
    total_products = db.query(Product).count()
    total_users = db.query(User).count()
    
    if total_products == 0 or total_users == 0:
        print("No data found in database. Generating sample data...")
        populate_database(num_products=100, num_users=50, num_interactions=500)
    
    # Try to load existing model
    recommender.load_model()
    
    if not recommender.is_trained:
        print("No trained model found. Training model...")
        recommender.train(db)
    
    db.close()
    
    print("System ready!")
    yield
    
    # Shutdown code
    print("Shutting down...")

# Create FastAPI app with lifespan
app = FastAPI(
    title="LLM-Powered Recommender System",
    description="A hybrid recommendation system with AI-generated explanations",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware - MUST be after app creation
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class RecommendationResponse(BaseModel):
    product_id: int
    product_name: str
    category: str
    brand: str
    price: float
    rating: float
    explanation: str
    score: float

class UserInteractionRequest(BaseModel):
    user_id: int
    product_id: int
    interaction_type: str
    rating: Optional[float] = None
    session_id: Optional[str] = None

class ProductResponse(BaseModel):
    id: int
    name: str
    description: str
    category: str
    subcategory: str
    price: float
    brand: str
    rating: float
    review_count: int
    image_url: str
    tags: List[str]

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    age: Optional[int]
    gender: Optional[str]
    location: Optional[str]
    preferences: dict

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "model_trained": recommender.is_trained,
        "llm_loaded": explainer.is_loaded
    }

# Get recommendations for a user
@app.get("/recommend/{user_id}", response_model=List[RecommendationResponse])
async def get_recommendations(
    user_id: int,
    n_recommendations: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db)
):
    """Get personalized recommendations for a user"""
    try:
        if not recommender.is_trained:
            raise HTTPException(status_code=503, detail="Recommendation model not trained yet")
        
        # Check if user exists
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        # Get recommendations with error handling
        recommendations = []
        try:
            recommendations = recommender.get_hybrid_recommendations(user_id, n_recommendations)
        except Exception as e:
            print(f"Error getting hybrid recommendations: {e}")
            traceback.print_exc()
        
        if not recommendations:
            # Fallback to popular items if no recommendations
            popular_products = db.query(Product).order_by(Product.rating.desc()).limit(n_recommendations).all()
            recommendations = [(p.id, 0.5) for p in popular_products]
        
        # Get product details and generate explanations
        result = []
        for product_id, score in recommendations:
            try:
                product = db.query(Product).filter(Product.id == product_id).first()
                if not product:
                    continue
                
                # Generate explanation with error handling
                explanation = "Great product recommendation for you"
                try:
                    explanation = explainer.generate_explanation(
                        user_id, 
                        product, 
                        f"Recommended with score {score:.3f}", 
                        db
                    )
                except Exception as e:
                    print(f"Error generating explanation for product {product_id}: {e}")
                    # Use fallback explanation
                    explanation = f"This {product.category} product matches your interests based on your browsing history"
                
                # Parse tags safely
                tags = []
                try:
                    tags = json.loads(product.tags) if product.tags else []
                except json.JSONDecodeError:
                    tags = []
                
                result.append(RecommendationResponse(
                    product_id=product.id,
                    product_name=product.name,
                    category=product.category,
                    brand=product.brand,
                    price=product.price,
                    rating=product.rating,
                    explanation=explanation,
                    score=score
                ))
            except Exception as e:
                print(f"Error processing product {product_id}: {e}")
                continue
        
        if not result:
            raise HTTPException(status_code=500, detail="Could not generate recommendations")
        
        return result[:n_recommendations]
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error in get_recommendations: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error generating recommendations: {str(e)}")

# Get similar products
@app.get("/similar/{product_id}", response_model=List[RecommendationResponse])
async def get_similar_products(
    product_id: int,
    n_similar: int = Query(default=5, ge=1, le=20),
    db: Session = Depends(get_db)
):
    """Get products similar to a given product"""
    try:
        if not recommender.is_trained:
            raise HTTPException(status_code=503, detail="Recommendation model not trained yet")
        
        # Check if product exists
        product = db.query(Product).filter(Product.id == product_id).first()
        if not product:
            raise HTTPException(status_code=404, detail="Product not found")
        
        # Get similar products
        similar_products = []
        try:
            similar_products = recommender.get_similar_products(product_id, n_similar)
        except Exception as e:
            print(f"Error getting similar products: {e}")
            traceback.print_exc()
        
        if not similar_products:
            # Fallback to same category products
            similar_products_db = db.query(Product).filter(
                Product.category == product.category,
                Product.id != product_id
            ).order_by(Product.rating.desc()).limit(n_similar).all()
            similar_products = [(p.id, 0.5) for p in similar_products_db]
        
        result = []
        for similar_id, score in similar_products:
            try:
                similar_product = db.query(Product).filter(Product.id == similar_id).first()
                if not similar_product:
                    continue
                
                # Generate explanation
                explanation = f"This product is similar to {product.name} because they share similar characteristics and are often liked by the same customers."
                
                result.append(RecommendationResponse(
                    product_id=similar_product.id,
                    product_name=similar_product.name,
                    category=similar_product.category,
                    brand=similar_product.brand,
                    price=similar_product.price,
                    rating=similar_product.rating,
                    explanation=explanation,
                    score=score
                ))
            except Exception as e:
                print(f"Error processing similar product {similar_id}: {e}")
                continue
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error in get_similar_products: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error finding similar products: {str(e)}")

# Record user interaction
@app.post("/interaction")
async def record_interaction(
    interaction: UserInteractionRequest,
    db: Session = Depends(get_db)
):
    """Record a user interaction (view, click, purchase, rating)"""
    try:
        # Validate user exists
        user = db.query(User).filter(User.id == interaction.user_id).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        # Validate product exists
        product = db.query(Product).filter(Product.id == interaction.product_id).first()
        if not product:
            raise HTTPException(status_code=404, detail="Product not found")
        
        # Validate interaction type
        valid_types = ["view", "click", "purchase", "rating"]
        if interaction.interaction_type not in valid_types:
            raise HTTPException(status_code=400, detail=f"Invalid interaction type. Must be one of: {valid_types}")
        
        # Validate rating for rating interactions
        if interaction.interaction_type == "rating" and (interaction.rating is None or not 1 <= interaction.rating <= 5):
            raise HTTPException(status_code=400, detail="Rating must be between 1 and 5 for rating interactions")
        
        # Create interaction record
        db_interaction = UserInteraction(
            user_id=interaction.user_id,
            product_id=interaction.product_id,
            interaction_type=interaction.interaction_type,
            rating=interaction.rating,
            session_id=interaction.session_id or f"session_{int(time.time())}",
            interaction_metadata=json.dumps({"source": "api"})
        )
        
        db.add(db_interaction)
        db.commit()
        
        return {"message": "Interaction recorded successfully", "interaction_id": db_interaction.id}
        
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        print(f"Error recording interaction: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error recording interaction: {str(e)}")

# Get user profile
@app.get("/user/{user_id}", response_model=UserResponse)
async def get_user_profile(user_id: int, db: Session = Depends(get_db)):
    """Get user profile information"""
    try:
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        preferences = {}
        try:
            preferences = json.loads(user.preferences) if user.preferences else {}
        except json.JSONDecodeError:
            preferences = {}
        
        return UserResponse(
            id=user.id,
            username=user.username,
            email=user.email,
            age=user.age,
            gender=user.gender,
            location=user.location,
            preferences=preferences
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error getting user profile: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error getting user profile: {str(e)}")

# Get product details
@app.get("/product/{product_id}", response_model=ProductResponse)
async def get_product(product_id: int, db: Session = Depends(get_db)):
    """Get product details"""
    try:
        product = db.query(Product).filter(Product.id == product_id).first()
        if not product:
            raise HTTPException(status_code=404, detail="Product not found")
        
        tags = []
        try:
            tags = json.loads(product.tags) if product.tags else []
        except json.JSONDecodeError:
            tags = []
        
        return ProductResponse(
            id=product.id,
            name=product.name,
            description=product.description,
            category=product.category,
            subcategory=product.subcategory,
            price=product.price,
            brand=product.brand,
            rating=product.rating,
            review_count=product.review_count,
            image_url=product.image_url,
            tags=tags
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error getting product: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error getting product: {str(e)}")

# Get products by category
@app.get("/products/category/{category}")
async def get_products_by_category(
    category: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db)
):
    """Get products by category"""
    try:
        products = db.query(Product).filter(
            Product.category.ilike(f"%{category}%")
        ).offset(offset).limit(limit).all()
        
        result = []
        for product in products:
            tags = []
            try:
                tags = json.loads(product.tags) if product.tags else []
            except json.JSONDecodeError:
                tags = []
                
            result.append(ProductResponse(
                id=product.id,
                name=product.name,
                description=product.description,
                category=product.category,
                subcategory=product.subcategory,
                price=product.price,
                brand=product.brand,
                rating=product.rating,
                review_count=product.review_count,
                image_url=product.image_url,
                tags=tags
            ))
        
        return result
    except Exception as e:
        print(f"Error getting products by category: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error getting products: {str(e)}")

# Search products
@app.get("/products/search")
async def search_products(
    q: str = Query(..., description="Search query"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db)
):
    """Search products by name, description, or tags"""
    try:
        products = db.query(Product).filter(
            Product.name.ilike(f"%{q}%") |
            Product.description.ilike(f"%{q}%") |
            Product.tags.ilike(f"%{q}%")
        ).offset(offset).limit(limit).all()
        
        result = []
        for product in products:
            tags = []
            try:
                tags = json.loads(product.tags) if product.tags else []
            except json.JSONDecodeError:
                tags = []
                
            result.append(ProductResponse(
                id=product.id,
                name=product.name,
                description=product.description,
                category=product.category,
                subcategory=product.subcategory,
                price=product.price,
                brand=product.brand,
                rating=product.rating,
                review_count=product.review_count,
                image_url=product.image_url,
                tags=tags
            ))
        
        return result
    except Exception as e:
        print(f"Error searching products: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error searching products: {str(e)}")

# Retrain model endpoint
@app.post("/retrain")
async def retrain_model(background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Retrain the recommendation model"""
    def train_model():
        try:
            db_session = next(get_db())
            recommender.train(db_session)
            db_session.close()
            print("Model retraining completed successfully!")
        except Exception as e:
            print(f"Error retraining model: {e}")
            traceback.print_exc()
    
    background_tasks.add_task(train_model)
    return {"message": "Model retraining started in background"}

# Get system statistics
@app.get("/stats")
async def get_system_stats(db: Session = Depends(get_db)):
    """Get system statistics"""
    try:
        total_products = db.query(Product).count()
        total_users = db.query(User).count()
        total_interactions = db.query(UserInteraction).count()
        
        # Get interaction type breakdown
        interaction_types = db.query(
            UserInteraction.interaction_type,
            func.count(UserInteraction.id)
        ).group_by(UserInteraction.interaction_type).all()
        
        # Get category breakdown
        categories = db.query(
            Product.category,
            func.count(Product.id)
        ).group_by(Product.category).all()
        
        return {
            "total_products": total_products,
            "total_users": total_users,
            "total_interactions": total_interactions,
            "interaction_types": dict(interaction_types),
            "categories": dict(categories),
            "model_trained": recommender.is_trained,
            "llm_loaded": explainer.is_loaded
        }
    except Exception as e:
        print(f"Error getting system stats: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error getting statistics: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug
    )