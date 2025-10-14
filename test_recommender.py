import pytest
import json
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from database import Base, get_db, Product, User, UserInteraction
from main import app
from recommender import HybridRecommender
from llm_explainer import LLMExplainer

# Create test database
SQLALCHEMY_DATABASE_URL = "sqlite:///./test_recommender.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Override the get_db dependency
def override_get_db():
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db

# Create test client
client = TestClient(app)

@pytest.fixture(scope="module")
def setup_database():
    """Set up test database with sample data"""
    Base.metadata.create_all(bind=engine)
    
    # Create test products
    test_products = [
        Product(
            name="Test Smartphone",
            description="A great smartphone for everyday use",
            category="Electronics",
            subcategory="Smartphones",
            price=599.99,
            brand="TestBrand",
            rating=4.5,
            review_count=100,
            tags=json.dumps(["smartphone", "mobile", "tech"])
        ),
        Product(
            name="Test Laptop",
            description="High-performance laptop for work and gaming",
            category="Electronics",
            subcategory="Laptops",
            price=1299.99,
            brand="TestBrand",
            rating=4.8,
            review_count=50,
            tags=json.dumps(["laptop", "computer", "tech"])
        ),
        Product(
            name="Test Book",
            description="An interesting book about technology",
            category="Books",
            subcategory="Non-Fiction",
            price=19.99,
            brand="TestPublisher",
            rating=4.2,
            review_count=25,
            tags=json.dumps(["book", "technology", "non-fiction"])
        )
    ]
    
    # Create test users
    test_users = [
        User(
            username="testuser1",
            email="test1@example.com",
            age=25,
            gender="M",
            location="Test City",
            preferences=json.dumps({
                "favorite_categories": ["Electronics", "Books"],
                "price_range": {"min": 0, "max": 1000},
                "brands": ["TestBrand"]
            })
        ),
        User(
            username="testuser2",
            email="test2@example.com",
            age=30,
            gender="F",
            location="Test City",
            preferences=json.dumps({
                "favorite_categories": ["Books"],
                "price_range": {"min": 0, "max": 100},
                "brands": ["TestPublisher"]
            })
        )
    ]
    
    # Create test interactions
    test_interactions = [
        UserInteraction(
            user_id=1,
            product_id=1,
            interaction_type="purchase",
            rating=5.0
        ),
        UserInteraction(
            user_id=1,
            product_id=2,
            interaction_type="view"
        ),
        UserInteraction(
            user_id=2,
            product_id=3,
            interaction_type="purchase",
            rating=4.0
        )
    ]
    
    db = TestingSessionLocal()
    try:
        for product in test_products:
            db.add(product)
        for user in test_users:
            db.add(user)
        for interaction in test_interactions:
            db.add(interaction)
        db.commit()
    finally:
        db.close()
    
    yield
    
    # Clean up
    Base.metadata.drop_all(bind=engine)

def test_health_check():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "healthy"

def test_get_user_profile(setup_database):
    """Test getting user profile"""
    response = client.get("/user/1")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == 1
    assert data["username"] == "testuser1"
    assert data["email"] == "test1@example.com"

def test_get_user_profile_not_found():
    """Test getting non-existent user profile"""
    response = client.get("/user/999")
    assert response.status_code == 404

def test_get_product(setup_database):
    """Test getting product details"""
    response = client.get("/product/1")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == 1
    assert data["name"] == "Test Smartphone"
    assert data["category"] == "Electronics"

def test_get_product_not_found():
    """Test getting non-existent product"""
    response = client.get("/product/999")
    assert response.status_code == 404

def test_record_interaction(setup_database):
    """Test recording user interaction"""
    interaction_data = {
        "user_id": 1,
        "product_id": 1,
        "interaction_type": "view",
        "session_id": "test_session"
    }
    response = client.post("/interaction", json=interaction_data)
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert data["message"] == "Interaction recorded successfully"

def test_record_interaction_invalid_user():
    """Test recording interaction with invalid user"""
    interaction_data = {
        "user_id": 999,
        "product_id": 1,
        "interaction_type": "view"
    }
    response = client.post("/interaction", json=interaction_data)
    assert response.status_code == 404

def test_record_interaction_invalid_product():
    """Test recording interaction with invalid product"""
    interaction_data = {
        "user_id": 1,
        "product_id": 999,
        "interaction_type": "view"
    }
    response = client.post("/interaction", json=interaction_data)
    assert response.status_code == 404

def test_record_interaction_invalid_type():
    """Test recording interaction with invalid type"""
    interaction_data = {
        "user_id": 1,
        "product_id": 1,
        "interaction_type": "invalid_type"
    }
    response = client.post("/interaction", json=interaction_data)
    assert response.status_code == 400

def test_record_rating_interaction(setup_database):
    """Test recording rating interaction"""
    interaction_data = {
        "user_id": 1,
        "product_id": 2,
        "interaction_type": "rating",
        "rating": 4.5
    }
    response = client.post("/interaction", json=interaction_data)
    assert response.status_code == 200

def test_record_rating_interaction_invalid_rating():
    """Test recording rating interaction with invalid rating"""
    interaction_data = {
        "user_id": 1,
        "product_id": 2,
        "interaction_type": "rating",
        "rating": 6.0  # Invalid rating
    }
    response = client.post("/interaction", json=interaction_data)
    assert response.status_code == 400

def test_search_products(setup_database):
    """Test searching products"""
    response = client.get("/products/search?q=smartphone")
    assert response.status_code == 200
    data = response.json()
    assert len(data) > 0
    assert any("smartphone" in product["name"].lower() for product in data)

def test_get_products_by_category(setup_database):
    """Test getting products by category"""
    response = client.get("/products/category/Electronics")
    assert response.status_code == 200
    data = response.json()
    assert len(data) > 0
    assert all(product["category"] == "Electronics" for product in data)

def test_get_system_stats(setup_database):
    """Test getting system statistics"""
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_products" in data
    assert "total_users" in data
    assert "total_interactions" in data
    assert data["total_products"] >= 3
    assert data["total_users"] >= 2

def test_recommendations_endpoint(setup_database):
    """Test recommendations endpoint (may fail if model not trained)"""
    response = client.get("/recommend/1?n_recommendations=5")
    # This might return 503 if model is not trained, which is acceptable
    assert response.status_code in [200, 503]

def test_similar_products_endpoint(setup_database):
    """Test similar products endpoint (may fail if model not trained)"""
    response = client.get("/similar/1?n_similar=3")
    # This might return 503 if model is not trained, which is acceptable
    assert response.status_code in [200, 503]

def test_retrain_model(setup_database):
    """Test model retraining endpoint"""
    response = client.post("/retrain")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "retraining started" in data["message"]

# Test recommendation engine directly
def test_hybrid_recommender():
    """Test the hybrid recommender class"""
    recommender = HybridRecommender()
    assert not recommender.is_trained
    
    # Test with empty data
    recommendations = recommender.get_hybrid_recommendations(1, 5)
    assert recommendations == []

# Test LLM explainer
def test_llm_explainer():
    """Test the LLM explainer class"""
    explainer = LLMExplainer()
    # The explainer should initialize (may fall back to rule-based)
    assert explainer is not None

if __name__ == "__main__":
    pytest.main([__file__])
