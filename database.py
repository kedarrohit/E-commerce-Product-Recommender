from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import os

# Get database URL from environment or use default
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./recommender.db")

# Create database engine
engine = create_engine(
    DATABASE_URL, 
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Product(Base):
    __tablename__ = "products"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    category = Column(String(100), nullable=False, index=True)
    subcategory = Column(String(100), index=True)
    price = Column(Float, nullable=False)
    brand = Column(String(100), index=True)
    rating = Column(Float, default=0.0)
    review_count = Column(Integer, default=0)
    image_url = Column(String(500))
    tags = Column(Text)  # JSON string of tags
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    interactions = relationship("UserInteraction", back_populates="product", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Product(id={self.id}, name='{self.name}', category='{self.category}')>"

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(100), unique=True, nullable=False, index=True)
    age = Column(Integer)
    gender = Column(String(10))
    location = Column(String(100))
    preferences = Column(Text)  # JSON string of user preferences
    created_at = Column(DateTime, default=datetime.utcnow)
    last_active = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    interactions = relationship("UserInteraction", back_populates="user", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<User(id={self.id}, username='{self.username}', email='{self.email}')>"

class UserInteraction(Base):
    __tablename__ = "user_interactions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    product_id = Column(Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=False, index=True)
    interaction_type = Column(String(20), nullable=False, index=True)  # view, click, purchase, rating
    rating = Column(Float)  # Only for rating interactions
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    session_id = Column(String(100), index=True)
    interaction_metadata = Column(Text)  # JSON string for additional data
    
    # Relationships
    user = relationship("User", back_populates="interactions")
    product = relationship("Product", back_populates="interactions")
    
    def __repr__(self):
        return f"<UserInteraction(id={self.id}, user_id={self.user_id}, product_id={self.product_id}, type='{self.interaction_type}')>"

# Create all tables
def create_tables():
    """Create all database tables"""
    try:
        Base.metadata.create_all(bind=engine)
        print("Database tables created successfully!")
    except Exception as e:
        print(f"Error creating database tables: {e}")

# Dependency to get database session
def get_db():
    """Dependency to get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Utility functions
def reset_database():
    """Drop all tables and recreate them (USE WITH CAUTION!)"""
    try:
        Base.metadata.drop_all(bind=engine)
        print("All tables dropped")
        create_tables()
    except Exception as e:
        print(f"Error resetting database: {e}")

def get_database_stats(db_session=None):
    """Get database statistics"""
    close_session = False
    if db_session is None:
        db_session = SessionLocal()
        close_session = True
    
    try:
        stats = {
            "products": db_session.query(Product).count(),
            "users": db_session.query(User).count(),
            "interactions": db_session.query(UserInteraction).count(),
        }
        return stats
    except Exception as e:
        print(f"Error getting database stats: {e}")
        return None
    finally:
        if close_session:
            db_session.close()