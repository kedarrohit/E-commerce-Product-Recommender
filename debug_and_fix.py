#!/usr/bin/env python3
"""
Debug and Fix Script for Recommender System
This script helps identify and fix common issues
"""

import sys
import os
import traceback
from database import SessionLocal, Product, User, UserInteraction, create_tables
from recommender import HybridRecommender
from llm_explainer import LLMExplainer

def check_database():
    """Check if database is properly set up"""
    print("🔍 Checking database...")
    try:
        db = SessionLocal()
        
        # Check tables exist
        products = db.query(Product).count()
        users = db.query(User).count()
        interactions = db.query(UserInteraction).count()
        
        print(f"✅ Database OK")
        print(f"   - Products: {products}")
        print(f"   - Users: {users}")
        print(f"   - Interactions: {interactions}")
        
        if products == 0 or users == 0:
            print("⚠️  Warning: Database is empty!")
            print("   Run: python -c 'from data_generator import populate_database; populate_database()'")
            db.close()
            return False
        
        db.close()
        return True
    except Exception as e:
        print(f"❌ Database Error: {e}")
        traceback.print_exc()
        return False

def check_model():
    """Check if recommendation model is trained"""
    print("\n🔍 Checking recommendation model...")
    try:
        recommender = HybridRecommender()
        
        # Try to load existing model
        recommender.load_model()
        
        if recommender.is_trained:
            print("✅ Model is trained and loaded")
            return True
        else:
            print("⚠️  Model not trained")
            print("   Training model now...")
            
            db = SessionLocal()
            try:
                recommender.train(db)
                print("✅ Model trained successfully!")
                return True
            except Exception as e:
                print(f"❌ Model training failed: {e}")
                traceback.print_exc()
                return False
            finally:
                db.close()
    except Exception as e:
        print(f"❌ Model Error: {e}")
        traceback.print_exc()
        return False

def test_recommendations():
    """Test generating recommendations"""
    print("\n🔍 Testing recommendation generation...")
    try:
        db = SessionLocal()
        recommender = HybridRecommender()
        explainer = LLMExplainer()
        
        # Load model
        recommender.load_model()
        
        if not recommender.is_trained:
            print("❌ Model not trained!")
            db.close()
            return False
        
        # Get first user
        user = db.query(User).first()
        if not user:
            print("❌ No users in database!")
            db.close()
            return False
        
        print(f"   Testing with user ID: {user.id} ({user.username})")
        
        # Try to get recommendations
        try:
            recommendations = recommender.get_hybrid_recommendations(user.id, 5)
            print(f"✅ Got {len(recommendations)} recommendations")
            
            if recommendations:
                # Try to generate explanation for first recommendation
                product_id, score = recommendations[0]
                product = db.query(Product).filter(Product.id == product_id).first()
                
                if product:
                    try:
                        explanation = explainer.generate_explanation(
                            user.id, product, f"Score: {score:.3f}", db
                        )
                        print(f"✅ Generated explanation: {explanation[:100]}...")
                    except Exception as e:
                        print(f"⚠️  Explanation generation failed: {e}")
                        traceback.print_exc()
            else:
                print("⚠️  No recommendations generated (this is OK for new users)")
            
            db.close()
            return True
            
        except Exception as e:
            print(f"❌ Recommendation generation failed: {e}")
            traceback.print_exc()
            db.close()
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        traceback.print_exc()
        return False

def check_user_exists(user_id: int):
    """Check if a specific user exists"""
    print(f"\n🔍 Checking user {user_id}...")
    try:
        db = SessionLocal()
        user = db.query(User).filter(User.id == user_id).first()
        
        if user:
            print(f"✅ User found: {user.username} ({user.email})")
            
            # Check user's interactions
            interactions = db.query(UserInteraction).filter(
                UserInteraction.user_id == user_id
            ).count()
            print(f"   - Interactions: {interactions}")
            
            db.close()
            return True
        else:
            print(f"❌ User {user_id} not found!")
            
            # Show available users
            users = db.query(User).limit(5).all()
            if users:
                print("   Available users:")
                for u in users:
                    print(f"   - ID {u.id}: {u.username}")
            
            db.close()
            return False
            
    except Exception as e:
        print(f"❌ Error checking user: {e}")
        traceback.print_exc()
        return False

def fix_all():
    """Try to fix all issues"""
    print("🔧 Attempting to fix all issues...\n")
    
    # 1. Create tables if needed
    print("1. Creating database tables...")
    try:
        create_tables()
        print("   ✅ Tables created/verified")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
    
    # 2. Check and populate database
    if not check_database():
        print("\n2. Populating database...")
        try:
            from data_generator import populate_database
            populate_database(num_products=100, num_users=50, num_interactions=500)
            print("   ✅ Database populated")
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            traceback.print_exc()
    
    # 3. Train model
    print("\n3. Training model...")
    if not check_model():
        print("   ❌ Model training failed!")
        return False
    
    # 4. Test everything
    print("\n4. Testing system...")
    if test_recommendations():
        print("\n✅ All systems operational!")
        return True
    else:
        print("\n❌ Some issues remain")
        return False

def main():
    """Main debug function"""
    print("🔧 Recommender System Debugger")
    print("=" * 50)
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "check":
            check_database()
            check_model()
            test_recommendations()
        elif command == "fix":
            fix_all()
        elif command == "user" and len(sys.argv) > 2:
            user_id = int(sys.argv[2])
            check_user_exists(user_id)
        elif command == "train":
            check_model()
        else:
            print(f"Unknown command: {command}")
            print("\nAvailable commands:")
            print("  python debug_and_fix.py check    - Check system status")
            print("  python debug_and_fix.py fix      - Fix all issues")
            print("  python debug_and_fix.py user <id> - Check specific user")
            print("  python debug_and_fix.py train    - Train model")
    else:
        # Default: run all checks
        print("Running full diagnostic...\n")
        db_ok = check_database()
        model_ok = check_model()
        test_ok = test_recommendations()
        
        print("\n" + "=" * 50)
        if db_ok and model_ok and test_ok:
            print("✅ All checks passed!")
        else:
            print("❌ Some checks failed. Run with 'fix' to attempt repairs:")
            print("   python debug_and_fix.py fix")

if __name__ == "__main__":
    main()