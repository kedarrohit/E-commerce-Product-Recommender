import random
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any
from faker import Faker
import numpy as np
from database import Product, User, UserInteraction, SessionLocal

fake = Faker()

# Product categories and subcategories
CATEGORIES = {
    "Electronics": ["Smartphones", "Laptops", "Headphones", "Cameras", "Tablets"],
    "Fashion": ["Men's Clothing", "Women's Clothing", "Shoes", "Accessories", "Jewelry"],
    "Home & Garden": ["Furniture", "Kitchen", "Decor", "Garden", "Tools"],
    "Books": ["Fiction", "Non-Fiction", "Science", "History", "Biography"],
    "Sports": ["Fitness", "Outdoor", "Team Sports", "Water Sports", "Winter Sports"],
    "Beauty": ["Skincare", "Makeup", "Hair Care", "Fragrance", "Bath & Body"],
    "Toys": ["Action Figures", "Board Games", "Educational", "Outdoor", "Collectibles"],
    "Automotive": ["Parts", "Accessories", "Tools", "Maintenance", "Electronics"]
}

# Brands by category
BRANDS = {
    "Electronics": ["Apple", "Samsung", "Sony", "Bose", "Canon", "Dell", "HP", "Lenovo"],
    "Fashion": ["Nike", "Adidas", "Zara", "H&M", "Levi's", "Calvin Klein", "Gucci", "Prada"],
    "Home & Garden": ["IKEA", "Wayfair", "Home Depot", "Target", "West Elm", "Pottery Barn"],
    "Books": ["Penguin", "Random House", "HarperCollins", "Simon & Schuster", "Macmillan"],
    "Sports": ["Nike", "Adidas", "Under Armour", "Puma", "Reebok", "New Balance"],
    "Beauty": ["L'Oreal", "Maybelline", "MAC", "Sephora", "Ulta", "NARS", "Urban Decay"],
    "Toys": ["LEGO", "Mattel", "Hasbro", "Fisher-Price", "Barbie", "Hot Wheels"],
    "Automotive": ["Bosch", "Mobil 1", "Castrol", "Michelin", "Bridgestone", "Goodyear"]
}

def generate_product_tags(category: str, subcategory: str, name: str) -> List[str]:
    """Generate relevant tags for a product"""
    tags = [category.lower(), subcategory.lower()]
    
    # Add category-specific tags
    if category == "Electronics":
        tags.extend(["tech", "gadget", "digital"])
    elif category == "Fashion":
        tags.extend(["style", "trendy", "fashionable"])
    elif category == "Books":
        tags.extend(["reading", "literature", "knowledge"])
    elif category == "Sports":
        tags.extend(["fitness", "active", "healthy"])
    
    # Add random descriptive tags
    descriptive_tags = ["popular", "trending", "quality", "affordable", "premium", "new", "bestseller"]
    tags.extend(random.sample(descriptive_tags, random.randint(1, 3)))
    
    return list(set(tags))

def generate_products(num_products: int = 1000) -> List[Dict[str, Any]]:
    """Generate sample product data"""
    products = []
    
    for i in range(num_products):
        category = random.choice(list(CATEGORIES.keys()))
        subcategory = random.choice(CATEGORIES[category])
        brand = random.choice(BRANDS.get(category, ["Generic"]))
        
        # Generate product name
        if category == "Electronics":
            name = f"{brand} {fake.word().title()} {subcategory}"
        elif category == "Fashion":
            name = f"{brand} {fake.word().title()} {subcategory}"
        else:
            name = f"{brand} {fake.catch_phrase()}"
        
        # Generate price based on category
        if category == "Electronics":
            price = round(random.uniform(50, 2000), 2)
        elif category == "Fashion":
            price = round(random.uniform(20, 500), 2)
        elif category == "Books":
            price = round(random.uniform(10, 50), 2)
        else:
            price = round(random.uniform(5, 300), 2)
        
        # Generate description
        description = fake.text(max_nb_chars=200)
        
        # Generate rating and review count
        rating = round(random.uniform(3.0, 5.0), 1)
        review_count = random.randint(0, 1000)
        
        # Generate tags
        tags = generate_product_tags(category, subcategory, name)
        
        product = {
            "name": name,
            "description": description,
            "category": category,
            "subcategory": subcategory,
            "price": price,
            "brand": brand,
            "rating": rating,
            "review_count": review_count,
            "image_url": f"https://picsum.photos/300/300?random={i}",
            "tags": json.dumps(tags),
            "created_at": fake.date_time_between(start_date="-1y", end_date="now"),
            "updated_at": fake.date_time_between(start_date="-6m", end_date="now")
        }
        products.append(product)
    
    return products

def generate_users(num_users: int = 500) -> List[Dict[str, Any]]:
    """Generate sample user data"""
    users = []
    
    for i in range(num_users):
        # Generate user preferences based on demographics
        age = random.randint(18, 80)
        gender = random.choice(["M", "F", "Other"])
        
        # Generate location
        location = f"{fake.city()}, {fake.state()}"
        
        # Generate preferences based on age and gender
        preferences = generate_user_preferences(age, gender)
        
        user = {
            "username": fake.user_name(),
            "email": fake.email(),
            "age": age,
            "gender": gender,
            "location": location,
            "preferences": json.dumps(preferences),
            "created_at": fake.date_time_between(start_date="-2y", end_date="now"),
            "last_active": fake.date_time_between(start_date="-30d", end_date="now")
        }
        users.append(user)
    
    return users

def generate_user_preferences(age: int, gender: str) -> Dict[str, Any]:
    """Generate user preferences based on demographics"""
    preferences = {
        "favorite_categories": [],
        "price_range": {"min": 0, "max": 1000},
        "brands": [],
        "interests": []
    }
    
    # Category preferences based on age and gender
    if age < 25:
        preferences["favorite_categories"] = random.sample(["Electronics", "Fashion", "Sports", "Toys"], 2)
    elif age < 40:
        preferences["favorite_categories"] = random.sample(["Electronics", "Fashion", "Home & Garden", "Books"], 2)
    else:
        preferences["favorite_categories"] = random.sample(["Books", "Home & Garden", "Beauty", "Automotive"], 2)
    
    # Gender-based preferences
    if gender == "F":
        if "Beauty" not in preferences["favorite_categories"]:
            preferences["favorite_categories"].append("Beauty")
    elif gender == "M":
        if "Sports" not in preferences["favorite_categories"]:
            preferences["favorite_categories"].append("Sports")
    
    # Price range based on age
    if age < 30:
        preferences["price_range"] = {"min": 0, "max": 200}
    elif age < 50:
        preferences["price_range"] = {"min": 50, "max": 500}
    else:
        preferences["price_range"] = {"min": 100, "max": 1000}
    
    # Random interests
    interests = ["technology", "fashion", "fitness", "cooking", "travel", "music", "art", "gaming"]
    preferences["interests"] = random.sample(interests, random.randint(2, 4))
    
    return preferences

def generate_interactions(users: List[Dict], products: List[Dict], num_interactions: int = 10000) -> List[Dict[str, Any]]:
    """Generate user interaction data"""
    interactions = []
    
    # Create interaction patterns based on user preferences
    for _ in range(num_interactions):
        user = random.choice(users)
        product = random.choice(products)
        
        # Check if interaction aligns with user preferences
        user_prefs = json.loads(user["preferences"])
        product_category = product["category"]
        
        # Higher probability for preferred categories
        if product_category in user_prefs["favorite_categories"]:
            interaction_prob = 0.7
        else:
            interaction_prob = 0.3
        
        if random.random() < interaction_prob:
            # Generate interaction type with weighted probabilities
            interaction_type = np.random.choice(
                ["view", "click", "purchase", "rating"],
                p=[0.5, 0.3, 0.15, 0.05]
            )
            
            # Generate rating for rating interactions
            rating = None
            if interaction_type == "rating":
                rating = round(random.uniform(1.0, 5.0), 1)
            
            # Generate timestamp (more recent interactions are more likely)
            days_ago = random.randint(0, 365)
            timestamp = datetime.now() - timedelta(days=days_ago)
            
            interaction = {
                "user_id": user["id"],
                "product_id": product["id"],
                "interaction_type": interaction_type,
                "rating": rating,
                "timestamp": timestamp,
                "session_id": fake.uuid4(),
                "interaction_metadata": json.dumps({"source": "web", "device": random.choice(["mobile", "desktop", "tablet"])})
            }
            interactions.append(interaction)
    
    return interactions

def populate_database(num_products: int = 1000, num_users: int = 500, num_interactions: int = 15000):
    """Populate the database with sample data"""
    db = SessionLocal()
    
    try:
        print("Generating products...")
        products_data = generate_products(num_products)
        
        print("Generating users...")
        users_data = generate_users(num_users)
        
        print("Inserting products into database...")
        for product_data in products_data:
            product = Product(**product_data)
            db.add(product)
        db.commit()
        
        print("Inserting users into database...")
        for user_data in users_data:
            user = User(**user_data)
            db.add(user)
        db.commit()
        
        # Get the inserted IDs for interactions
        products = db.query(Product).all()
        users = db.query(User).all()
        
        # Update the data with actual IDs
        for i, product in enumerate(products):
            products_data[i]["id"] = product.id
        for i, user in enumerate(users):
            users_data[i]["id"] = user.id
        
        print("Generating interactions...")
        interactions_data = generate_interactions(users_data, products_data, num_interactions)
        
        print("Inserting interactions into database...")
        for interaction_data in interactions_data:
            interaction = UserInteraction(**interaction_data)
            db.add(interaction)
        db.commit()
        
        print(f"Database populated successfully!")
        print(f"- Products: {len(products_data)}")
        print(f"- Users: {len(users_data)}")
        print(f"- Interactions: {len(interactions_data)}")
        
    except Exception as e:
        print(f"Error populating database: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    from database import create_tables
    create_tables()
    populate_database()
