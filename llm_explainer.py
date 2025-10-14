import json
from typing import Dict, List, Any, Optional
from database import Product, User, UserInteraction, SessionLocal

class LLMExplainer:
    def __init__(self):
        self.is_loaded = False
    
    def get_user_profile(self, user_id: int, db_session) -> Dict[str, Any]:
        """Get detailed user profile and interaction history"""
        user = db_session.query(User).filter(User.id == user_id).first()
        if not user:
            return {}
        
        # Get user's recent interactions with products
        recent_interactions = db_session.query(UserInteraction, Product).join(
            Product, UserInteraction.product_id == Product.id
        ).filter(
            UserInteraction.user_id == user_id
        ).order_by(UserInteraction.timestamp.desc()).limit(15).all()
        
        preferences = json.loads(user.preferences) if user.preferences else {}
        
        # Extract patterns from recent activity
        recent_categories = {}
        recent_brands = {}
        recent_prices = []
        avg_rating_viewed = 0
        
        for interaction, product in recent_interactions:
            # Category frequency
            cat = product.category
            recent_categories[cat] = recent_categories.get(cat, 0) + 1
            
            # Brand frequency
            brand = product.brand
            recent_brands[brand] = recent_brands.get(brand, 0) + 1
            
            # Price range
            recent_prices.append(product.price)
            
            # Average rating of viewed items
            avg_rating_viewed += product.rating
        
        if recent_interactions:
            avg_rating_viewed = avg_rating_viewed / len(recent_interactions)
        
        return {
            'age': user.age,
            'gender': user.gender,
            'location': user.location,
            'favorite_categories': preferences.get('favorite_categories', []),
            'favorite_brands': preferences.get('brands', []),
            'price_range': preferences.get('price_range', {'min': 0, 'max': 1000}),
            'recent_categories': sorted(recent_categories.items(), key=lambda x: x[1], reverse=True),
            'recent_brands': sorted(recent_brands.items(), key=lambda x: x[1], reverse=True),
            'recent_prices': recent_prices,
            'avg_rating_viewed': avg_rating_viewed,
            'recent_products': [
                {
                    'name': product.name,
                    'category': product.category,
                    'brand': product.brand,
                    'price': product.price,
                    'rating': product.rating,
                    'type': interaction.interaction_type
                }
                for interaction, product in recent_interactions[:5]
            ]
        }
    
    def generate_explanation(self, user_id: int, product: Product, reason: str, db_session) -> str:
        """Generate a unique, realistic explanation for why this product is recommended"""
        try:
            user_profile = self.get_user_profile(user_id, db_session)
        except Exception as e:
            print(f"Warning: Could not get user profile: {e}")
            user_profile = {}
        
        if not user_profile:
            return f"This {product.category} product matches your interests."
        
        explanations = []
        
        # 1. Category matching - SPECIFIC to product
        fav_cats = user_profile.get('favorite_categories', [])
        if product.category in fav_cats:
            explanations.append({
                'weight': 0.25,
                'text': f"You frequently browse {product.category} items, and this one stands out"
            })
        
        # 2. Recent category behavior - MORE SPECIFIC
        recent_cats = [cat for cat, count in user_profile.get('recent_categories', [])[:3]]
        if product.category in recent_cats:
            cat_count = dict(user_profile.get('recent_categories', [])).get(product.category, 0)
            if cat_count >= 3:
                explanations.append({
                    'weight': 0.2,
                    'text': f"Based on your recent activity in {product.category}, this product aligns perfectly"
                })
        
        # 3. Brand matching - SPECIFIC
        if product.brand in user_profile.get('favorite_brands', []):
            explanations.append({
                'weight': 0.2,
                'text': f"{product.brand} is a brand you trust, and this is one of their quality offerings"
            })
        
        # 4. Rating quality - COMPARATIVE to what user views
        avg_rating = user_profile.get('avg_rating_viewed', 3.5)
        if product.rating >= avg_rating + 0.5:
            explanations.append({
                'weight': 0.15,
                'text': f"At {product.rating}/5 stars with {product.review_count} reviews, it's highly rated compared to items you typically view"
            })
        elif product.rating >= avg_rating:
            explanations.append({
                'weight': 0.15,
                'text': f"With a solid {product.rating}/5 rating, this matches the quality level you usually prefer"
            })
        
        # 5. Price alignment - SPECIFIC ANALYSIS
        recent_prices = user_profile.get('recent_prices', [])
        if recent_prices:
            avg_price = sum(recent_prices) / len(recent_prices)
            price_diff = abs(product.price - avg_price)
            
            if price_diff < (avg_price * 0.2):  # Within 20% of typical price
                explanations.append({
                    'weight': 0.1,
                    'text': f"At ${product.price:.2f}, it's priced in line with similar products you browse"
                })
            elif product.price < avg_price * 0.8:  # Good value
                savings = ((avg_price - product.price) / avg_price * 100)
                explanations.append({
                    'weight': 0.12,
                    'text': f"This offers great value at ${product.price:.2f}, roughly {savings:.0f}% less than similar items you view"
                })
        
        # 6. Similar products user liked - CONTEXTUAL
        recent_prods = user_profile.get('recent_products', [])
        similar_liked = [p for p in recent_prods if p['category'] == product.category and p['rating'] >= 4.0]
        if similar_liked and similar_liked[0]['type'] in ['purchase', 'rating']:
            explanations.append({
                'weight': 0.15,
                'text': f"Similar to {similar_liked[0]['name']}, which you've shown strong interest in"
            })
        
        # 7. Cross-category interest
        if len(user_profile.get('recent_categories', [])) > 1:
            all_recent_cats = [cat for cat, _ in user_profile.get('recent_categories', [])]
            if product.category not in all_recent_cats and product.rating >= 4.2:
                explanations.append({
                    'weight': 0.08,
                    'text': f"New to {product.category}? This highly-rated item is worth exploring"
                })
        
        # 8. Trending/Popular in category - OBJECTIVE
        if product.review_count >= 100 and product.rating >= 4.0:
            explanations.append({
                'weight': 0.1,
                'text': f"It's a bestseller in {product.category} with {product.review_count}+ verified reviews"
            })
        
        # 9. New/Featured - if it's recent
        if explanations:  # Only if we have other reasons
            explanations.append({
                'weight': 0.05,
                'text': f"Recommended by our AI based on your browsing patterns"
            })
        
        # If no specific reasons found, use fallbacks
        if not explanations:
            if product.rating >= 4.5:
                explanations.append({'weight': 1.0, 'text': f"Highly rated {product.category} item"})
            elif product.rating >= 4.0:
                explanations.append({'weight': 1.0, 'text': f"Well-reviewed {product.category} product"})
            else:
                explanations.append({'weight': 1.0, 'text': f"Popular {product.category} from {product.brand}"})
        
        # Normalize weights and select top explanation(s)
        total_weight = sum(e['weight'] for e in explanations)
        for exp in explanations:
            exp['weight'] = exp['weight'] / total_weight if total_weight > 0 else 0
        
        # Sort by weight and pick best 1-2 explanations
        sorted_exps = sorted(explanations, key=lambda x: x['weight'], reverse=True)
        
        if len(sorted_exps) >= 2 and sorted_exps[1]['weight'] > 0.15:
            # Combine top 2 if second is significant
            combined = f"{sorted_exps[0]['text']}. Also, {sorted_exps[1]['text'].lower()}"
            return combined
        else:
            # Use top explanation
            return sorted_exps[0]['text']
    
    def load_model(self):
        """Placeholder - explanations are rule-based"""
        self.is_loaded = True