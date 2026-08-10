from typing import Any
import os
import re

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# FOOD STALL TRACKER
# Scikit-learn Hybrid Food Recommendation API
# ============================================================

app = FastAPI(
    title="Food Stall Tracker Recommendation API",
    version="1.0.0"
)


# ============================================================
# CORS
# Allows your frontend to communicate with this backend
# ============================================================

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "FST_ALLOWED_ORIGINS",
        "http://localhost,http://127.0.0.1"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST MODEL
# ============================================================

class RecommendationRequest(BaseModel):
    query: str = ""

    filters: dict[str, Any] = Field(
        default_factory=dict
    )

    user_id: str = "guest"

    time: str | None = None

    stalls: list[dict[str, Any]] = Field(
        default_factory=list
    )


# ============================================================
# HELPER: CONVERT PRICE TO NUMBER
# ============================================================

def get_price(value):
    """
    Converts prices such as:

        RM 5.50
        RM5.50
        5.50
        "5.50"

    into:

        5.50
    """

    if value is None:
        return 0.0

    match = re.search(
        r"\d+(?:\.\d+)?",
        str(value)
    )

    if match:
        return float(match.group())

    return 0.0


# ============================================================
# HELPER: INFER FOOD CATEGORY
# ============================================================

def infer_category(name):
    """
    Attempts to identify the food category
    when the menu item does not already have one.
    """

    name = str(name).strip().lower()

    category_names = {
        "rice": "Rice",
        "noodles": "Noodles",
        "western": "Western",
        "fried food": "Fried Food",
        "beverages": "Beverages",
        "desserts": "Desserts",
        "soup": "Soup",
        "vegetarian": "Vegetarian",
        "breakfast": "Breakfast",
        "others": "Others"
    }

    if name in category_names:
        return category_names[name]

    if any(word in name for word in [
        "drink",
        "tea",
        "coffee",
        "juice",
        "beverage",
        "teh",
        "kopi"
    ]):
        return "Beverages"

    if any(word in name for word in [
        "dessert",
        "cendol",
        "ice cream",
        "cake",
        "pudding"
    ]):
        return "Desserts"

    if any(word in name for word in [
        "soup",
        "sup"
    ]):
        return "Soup"

    if any(word in name for word in [
        "vegetarian",
        "vegan",
        "veggie",
        "plant-based",
        "tofu"
    ]):
        return "Vegetarian"

    if any(word in name for word in [
        "breakfast",
        "roti",
        "toast",
        "bread",
        "sandwich",
        "cereal"
    ]):
        return "Breakfast"

    if any(word in name for word in [
        "burger",
        "pizza",
        "western",
        "pasta",
        "spaghetti",
        "steak",
        "chop"
    ]):
        return "Western"

    if any(word in name for word in [
        "noodle",
        "noodles",
        "mee",
        "mi",
        "kway teow",
        "ramen"
    ]):
        return "Noodles"

    if any(word in name for word in [
        "rice",
        "nasi"
    ]):
        return "Rice"

    if any(word in name for word in [
        "fried",
        "goreng",
        "nugget",
        "wings"
    ]):
        return "Fried Food"

    return "Others"


# ============================================================
# CONVERT STALL DATA INTO MENU ITEMS
# ============================================================

def flatten_stalls(stalls):

    items = []

    for stall in stalls:

        menu = stall.get("menu", [])

        if not isinstance(menu, list):
            continue

        for item in menu:

            # Skip unavailable food
            if item.get("available", True) is False:
                continue

            name = item.get(
                "name",
                "Unknown Food"
            )

            category = item.get(
                "category"
            ) or infer_category(name)

            description = item.get(
                "description",
                ""
            )

            spicy = bool(item.get("spicy", False))

            stall_name = stall.get(
                "title",
                ""
            )

            # Text used by TF-IDF
            searchable_text = " ".join([
                str(name),
                str(category),
                str(description),
                str(stall_name),
                "spicy pedas" if spicy else ""
            ]).lower()

            raw_distance = stall.get("distKm")
            distance_available = raw_distance is not None

            items.append({

                "stallId": stall.get("id"),

                "stallTitle": stall_name,

                "stallProfileImage": stall.get("profileImage", ""),

                "stallStatus": stall.get(
                    "status",
                    "Unknown"
                ),

                "stallRating": float(
                    stall.get("rating") or 0
                ),

                "distKm": float(raw_distance) if distance_available else None,
                "distanceAvailable": distance_available,

                "itemId": item.get(
                    "id",
                    name
                ),

                "name": name,

                "price": get_price(
                    item.get("price")
                ),

                "category": category,

                "image": item.get("image", ""),

                "spicy": spicy,

                "description": description,

                "text": searchable_text
            })

    return items


# ============================================================
# EXTRACT SEARCH TERMS
# ============================================================

def extract_search_terms(query):

    query = str(query).lower()

    terms = []

    # --------------------------------------------------------
    # FOOD GROUPS
    # --------------------------------------------------------

    groups = [

        (
            r"\b(chicken|ayam)\b",
            ["chicken", "ayam"]
        ),

        (
            r"\b(rice|nasi)\b",
            ["rice", "nasi"]
        ),

        (
            r"\b(noodle|noodles|mee|mi)\b",
            ["noodle", "mee"]
        ),

        (
            r"\b(burger|western)\b",
            ["burger", "western"]
        ),

        (
            r"\b(drink|drinks|beverage|beverages|tea|coffee)\b",
            ["drink", "beverage", "tea", "coffee"]
        ),

        (
            r"\b(soup|sup)\b",
            ["soup", "sup"]
        ),

        (
            r"\b(spicy|sambal|pedas)\b",
            ["spicy", "sambal", "pedas"]
        ),

        (
            r"\b(breakfast|sarapan)\b",
            ["breakfast", "sarapan"]
        ),

        (
            r"\b(rain|rainy|cold|weather|hujan)\b",
            ["soup", "noodle", "hot", "tea"]
        )
    ]

    for pattern, words in groups:

        if re.search(pattern, query):

            terms.extend(words)

    # --------------------------------------------------------
    # REMOVE COMMON WORDS
    # --------------------------------------------------------

    ignored_words = {

        "i",
        "want",
        "need",
        "recommend",
        "recommendation",
        "suggest",
        "suggestion",
        "find",
        "show",
        "me",
        "for",
        "food",
        "foods",
        "something",
        "please",
        "with",
        "from",
        "stall",
        "stalls",
        "under",
        "below",
        "less",
        "than",
        "maximum",
        "max",
        "budget",
        "rm",
        "open",
        "available",
        "now",
        "cheap",
        "best",
        "good",
        "nice",
        "can",
        "you",
        "a",
        "an",
        "the",
        "and",
        "or",
        "near",
        "nearby",
        "closest",
        "rating",
        "rated",
        "above",
        "over"
    }

    words = re.sub(
        r"[^a-z0-9\s]",
        " ",
        query
    ).split()

    for word in words:

        if (
            len(word) > 1
            and word not in ignored_words
            and not word.isdigit()
        ):

            terms.append(word)

    # Remove duplicates
    return list(
        dict.fromkeys(terms)
    )


# ============================================================
# FILTER FOOD
# ============================================================

def passes_filters(item, filters):

    # --------------------------------------------------------
    # STRICT USER WORDS
    # Every recognised food group in the question must match.
    # This prevents a request for chicken rice from returning
    # unrelated burgers, drinks or noodles merely because they
    # have a high recommendation score.
    # --------------------------------------------------------

    requested_stall_ids = filters.get("requestedStallIds") or []
    if requested_stall_ids and item["stallId"] not in requested_stall_ids:
        return False

    requested_item_names = [
        str(name).strip().lower()
        for name in (filters.get("requestedItemNames") or [])
        if str(name).strip()
    ]
    if requested_item_names and str(item["name"]).strip().lower() not in requested_item_names:
        return False

    requested_food_groups = filters.get("requestedFoodGroups") or []
    for group in requested_food_groups:
        if not isinstance(group, dict):
            continue
        alternatives = [
            str(term).strip().lower()
            for term in (group.get("alternatives") or [])
            if str(term).strip()
        ]
        if alternatives and not any(term in item["text"] for term in alternatives):
            return False

    # --------------------------------------------------------
    # MAX PRICE
    # --------------------------------------------------------

    max_price = filters.get(
        "maxPrice"
    )

    if max_price is not None:

        if item["price"] > float(max_price):
            return False

    # --------------------------------------------------------
    # OPEN STALL
    # --------------------------------------------------------

    if filters.get("openOnly"):

        if item["stallStatus"].lower() != "open":

            return False

    # --------------------------------------------------------
    # NEARBY
    # --------------------------------------------------------

    max_distance = filters.get("maxDistance")

    if max_distance is not None:

        if item["distKm"] is None or item["distKm"] > float(max_distance):

            return False

    elif filters.get("nearbyOnly"):

        if item["distKm"] is None or item["distKm"] > 1:

            return False

    # --------------------------------------------------------
    # MINIMUM RATING
    # --------------------------------------------------------

    min_rating = filters.get(
        "minRating"
    )

    if min_rating:

        if item["stallRating"] < float(min_rating):

            return False

    # --------------------------------------------------------
    # SPICY ONLY
    # --------------------------------------------------------

    if filters.get("spicyOnly"):

        if not item["spicy"] and not re.search(
            r"sambal|spicy|pedas",
            item["text"],
            re.IGNORECASE
        ):

            return False

    # --------------------------------------------------------
    # NON-SPICY
    # --------------------------------------------------------

    if filters.get("nonSpicy"):

        if item["spicy"] or re.search(
            r"sambal|spicy|pedas|mamak",
            item["text"],
            re.IGNORECASE
        ):

            return False

    # --------------------------------------------------------
    # VEGETARIAN
    # --------------------------------------------------------

    if filters.get("vegetarianOnly"):

        if not re.search(
            r"vegetarian|veggie|vegetable|vegan|plant",
            item["text"],
            re.IGNORECASE
        ):

            return False

    # --------------------------------------------------------
    # WESTERN
    # --------------------------------------------------------

    if filters.get("westernOnly"):

        if item["category"] != "Western":

            return False

    # --------------------------------------------------------
    # DRINK ONLY
    # --------------------------------------------------------

    if filters.get("drinkOnly"):

        if not re.search(
            r"drink|beverage|tea|coffee|juice|teh|kopi",
            item["text"],
            re.IGNORECASE
        ):

            return False

    # --------------------------------------------------------
    # FOOD ONLY (exclude beverages)
    # --------------------------------------------------------

    if filters.get("foodOnly"):

        if item["category"] == "Beverages":

            return False

    # --------------------------------------------------------
    # HOT ONLY (exclude anything described as iced/cold)
    # --------------------------------------------------------

    if filters.get("hotOnly"):

        if re.search(
            r"ice|iced|cold",
            item["text"],
            re.IGNORECASE
        ):

            return False

    # --------------------------------------------------------
    # ICED ONLY
    # --------------------------------------------------------

    if filters.get("icedOnly"):

        if not re.search(
            r"ice|iced|cold",
            item["text"],
            re.IGNORECASE
        ):

            return False

    return True


# ============================================================
# CONTEXT SCORE
# ============================================================

def calculate_context_score(
    item,
    filters
):

    score = 0.0

    # --------------------------------------------------------
    # STALL OPEN
    # --------------------------------------------------------

    if item["stallStatus"].lower() == "open":

        score += 0.15

    # --------------------------------------------------------
    # RATING
    # --------------------------------------------------------

    rating = min(
        max(item["stallRating"], 0),
        5
    ) / 5

    score += rating * 0.20

    # --------------------------------------------------------
    # DISTANCE
    # --------------------------------------------------------

    if item["distKm"] is not None and item["distKm"] <= 0.5:

        score += 0.20

    elif item["distKm"] is not None and item["distKm"] <= 1:

        score += 0.10

    # --------------------------------------------------------
    # PRICE
    # --------------------------------------------------------

    max_price = filters.get(
        "maxPrice"
    )

    if max_price:

        if item["price"] <= float(max_price):

            score += 0.15

    return min(
        score,
        1.0
    )


# ============================================================
# CONTENT SCORE USING TF-IDF
# ============================================================

def calculate_content_scores(
    items,
    query
):

    if not items:

        return np.array([])

    documents = [
        item["text"]
        for item in items
    ]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(
        documents
    )

    # --------------------------------------------------------
    # Extract meaningful query terms
    # --------------------------------------------------------

    terms = extract_search_terms(
        query
    )

    search_text = " ".join(
        terms
    )

    if not search_text:

        search_text = query

    query_vector = vectorizer.transform(
        [search_text]
    )

    scores = cosine_similarity(
        query_vector,
        matrix
    ).flatten()

    return scores


# ============================================================
# MAIN RECOMMENDATION ENDPOINT
# ============================================================

@app.post("/recommendations")
def recommend(
    request: RecommendationRequest
):

    # --------------------------------------------------------
    # GET FOOD DATA
    # --------------------------------------------------------

    items = flatten_stalls(
        request.stalls
    )

    if not items:

        return {
            "recommendations": [],
            "aiUsed": False,
            "model": "scikit-learn hybrid",
            "searchWords": []
        }

    # --------------------------------------------------------
    # GET FILTERS
    # --------------------------------------------------------

    filters = request.filters or {}

    # --------------------------------------------------------
    # APPLY HARD FILTERS
    # --------------------------------------------------------

    candidates = [

        item

        for item in items

        if passes_filters(
            item,
            filters
        )

    ]

    if not candidates:

        return {
            "recommendations": [],
            "aiUsed": True,
            "model": "scikit-learn hybrid",
            "searchWords": extract_search_terms(
                request.query
            )
        }

    # --------------------------------------------------------
    # CONTENT SCORE
    # --------------------------------------------------------

    content_scores = calculate_content_scores(
        candidates,
        request.query
    )

    # --------------------------------------------------------
    # CREATE RECOMMENDATIONS
    # --------------------------------------------------------

    results = []

    for index, item in enumerate(
        candidates
    ):

        content_score = float(
            content_scores[index]
        )

        # ----------------------------------------------------
        # BEHAVIOUR SCORE
        #
        # Currently neutral because database/history
        # has NOT been connected yet.
        #
        # We will replace this later.
        # ----------------------------------------------------

        behaviour_score = 0.0

        # ----------------------------------------------------
        # CONTEXT SCORE
        # ----------------------------------------------------

        context_score = calculate_context_score(
            item,
            filters
        )

        # ----------------------------------------------------
        # HYBRID SCORE
        #
        # Content       = 60%
        # Behaviour     = 20%
        # Context       = 20%
        # ----------------------------------------------------

        final_score = (

            (content_score * 0.60)

            +

            (behaviour_score * 0.20)

            +

            (context_score * 0.20)

        )

        # ----------------------------------------------------
        # REASON
        # ----------------------------------------------------

        has_strict_requirements = bool(
            filters.get("requestedFoodGroups")
            or filters.get("requestedItemNames")
            or filters.get("requestedStallIds")
        )

        if has_strict_requirements:

            reason = (
                "Matches every recognised requirement in your request"
            )

        elif content_score > 0.3:

            reason = (
                "Matches your food preference"
            )

        elif context_score > 0.5:

            reason = (
                "Recommended based on "
                "rating, availability, price "
                "and distance"
            )

        else:

            reason = (
                "Recommended based on "
                "available food information"
            )

        results.append({

            "stallId":
                item["stallId"],

            "stallTitle":
                item["stallTitle"],

            "itemId":
                item["itemId"],

            "name":
                item["name"],

            "price":
                item["price"],

            "category":
                item["category"],

            "spicy":
                item["spicy"],

            "stallRating":
                item["stallRating"],

            "distance":
                item["distKm"],

            "image":
                item.get("image", ""),

            "stallProfileImage":
                item.get("stallProfileImage", ""),

            "score":
                round(
                    final_score,
                    4
                ),

            "contentScore":
                round(
                    content_score,
                    4
                ),

            "behaviourScore":
                round(
                    behaviour_score,
                    4
                ),

            "contextScore":
                round(
                    context_score,
                    4
                ),

            "reason":
                reason

        })

    # --------------------------------------------------------
    # SORT
    # --------------------------------------------------------

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    # --------------------------------------------------------
    # RETURN TOP 6
    # --------------------------------------------------------

    return {

        "recommendations":
            results[:6],

        "aiUsed":
            True,

        "model":
            "Scikit-learn Hybrid Recommendation",

        "searchWords":
            extract_search_terms(
                request.query
            )

    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {

        "status": "ok",

        "model":
            "Scikit-learn Hybrid Recommendation",

        "database":
            "not connected",

        "personalization":
            "ready for user history"

    }


# ============================================================
# RUN DIRECTLY
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "recommendation_api:app",
        host=os.getenv("FST_AI_HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", os.getenv("FST_AI_PORT", "8002"))),
        reload=os.getenv("FST_AI_RELOAD", "0") == "1"
    )
