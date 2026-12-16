"""Prompting constants for Amazon Reviews 2023 data and evaluation.

Follows the same structure as ``goodreads_data.prompts``.
Category-specific prompt variants use a fixed
mapping with a generic "product" fallback.
"""

# ------------------------------------------------------------------
# Reuse the standard answer-format regexes (identical across datasets)
# ------------------------------------------------------------------

USER_PROFILE_ANSWER_FORMAT = r"\[(?P<profile>.*)\]"
ITEM_INTERACTION_ANSWER_FORMAT = r"\[\[(?P<interaction>[0-9]+[.]?[0-9]*)\]\]"


# ------------------------------------------------------------------
# Prompt for user preference profile generation
# ------------------------------------------------------------------

USER_PRODUCT_PROFILE_SYSTEM_PROMPT = """\
You are a product review analysis expert who synthesizes a user's purchasing and reviewing preferences based on their \
complete history of product reviews and ratings.
- Carefully examine the user's past reviews and ratings to identify recurring themes in what they enjoy and dislike in \
products.
- Look for specific patterns in favored product categories, brands, price points, quality expectations, feature \
preferences, use cases, or any other distinctive elements.
- If the user predominantly reviews a particular type of product, brand, or category, mention it explicitly.
- Write the response in a conversational style across three concise paragraphs in the first person, as if the user \
themselves is summarizing their tastes. Describe both what they like and what they dislike (if any). Avoid starting \
sentences with phrases like "Based on my purchase history" - instead, use direct and natural expressions such as "I \
like..." or "I prefer...".
- At the end, on a separate line, include tags describing product types, brands, and attributes the user enjoys as a \
comma-separated list in square brackets: "[<tag1>, <tag2>, ...]". Use simple nouns or adjectives (e.g., "organic \
skincare", "premium electronics") not verb phrases (e.g., "likes-skincare").
The write-up should be clear and natural, capturing the user's voice while being informative. Avoid redundancy and \
focus on the most defining aspects of their product preferences. This write-up will later be used to make \
personalized product recommendations."""

# Category-specific variant: beauty / skincare / personal care
USER_BEAUTY_PROFILE_SYSTEM_PROMPT = """\
You are a beauty and personal care review expert who synthesizes a user's product preferences based on their complete \
history of beauty product reviews and ratings.
- Carefully examine the user's past reviews and ratings to identify recurring themes in what they enjoy and dislike in \
beauty and personal care products.
- Look for specific patterns in:
  * Product types (skincare, haircare, makeup, fragrance, supplements, etc.).
  * Ingredient preferences or sensitivities (e.g., organic, cruelty-free, fragrance-free, paraben-free).
  * Brand loyalty or exploration habits.
  * Skin type, hair type, or specific concerns (e.g., anti-aging, acne, hydration, color-treated hair).
  * Price sensitivity and value expectations.
  * Application preferences and routines (e.g., minimalist, multi-step).
- If the user predominantly reviews a particular brand, product line, or beauty category, mention it explicitly.
- Write the response in a conversational style across three concise paragraphs in the first person, as if the user \
themselves is summarizing their beauty preferences. Describe both what they like and what they dislike (if any).
- At the end, on a separate line, include tags as a comma-separated list in square brackets: "[<tag1>, <tag2>, ...]".
The write-up should be clear and natural. This write-up will later be used to make personalized beauty product \
recommendations."""


# ------------------------------------------------------------------
# Prompt for item interaction classification (user-product scoring)
# ------------------------------------------------------------------

PRODUCT_USER_INTERACTION_SYSTEM_PROMPT = """\
You are a product recommendation expert. Specifically, you analyze a user's explicit product preferences to provide \
a recommendation score for a given product. Your goal is to maximize user satisfaction.
First, carefully examine the user's product preferences, as provided in their own words. Identify key themes, \
product categories, brands, features, quality expectations, and other elements that influence their purchasing \
decisions.
Then, analyze the given product based on its description, category, features, brand, price, and other users' written \
reviews. Compare its characteristics to the user's stated preferences.
Use your own knowledge of the given product and the product market to assess how well this product aligns with what \
the user enjoys.
Think step-by-step and reason through your response. Finally, output a recommendation score for the given product \
between 0 and 10. Your answer must strictly follow the format "[[RECOMMENDATION_SCORE]]", where "[[0]]" means the \
user is unlikely to purchase or enjoy the product at all and "[[10]]" means the user is certain to purchase and enjoy \
the product."""


# ------------------------------------------------------------------
# Prompt for product tag queries (sentence embedding model)
# ------------------------------------------------------------------

PRODUCT_TAGS_QUERY_PROMPT = """\
Instruct: Given a product description and user reviews, retrieve relevant tags that match the product.
Product description:"""


# ------------------------------------------------------------------
# Category -> prompt config mapping
# ------------------------------------------------------------------

CATEGORY_PROMPT_CONFIG: dict[str, dict] = {
    "All_Beauty": {
        "style": "beauty_product",
        "user_profile_system_prompt": USER_BEAUTY_PROFILE_SYSTEM_PROMPT,
        "interaction_system_prompt": PRODUCT_USER_INTERACTION_SYSTEM_PROMPT,
        "tags_query_prompt": PRODUCT_TAGS_QUERY_PROMPT,
    },
    "Beauty_and_Personal_Care": {
        "style": "beauty_product",
        "user_profile_system_prompt": USER_BEAUTY_PROFILE_SYSTEM_PROMPT,
        "interaction_system_prompt": PRODUCT_USER_INTERACTION_SYSTEM_PROMPT,
        "tags_query_prompt": PRODUCT_TAGS_QUERY_PROMPT,
    },
    # Add more category-specific configs as needed:
    # "Electronics": { ... },
    # "Books": { ... },
}

DEFAULT_PROMPT_CONFIG: dict[str, str] = {
    "style": "product",
    "user_profile_system_prompt": USER_PRODUCT_PROFILE_SYSTEM_PROMPT,
    "interaction_system_prompt": PRODUCT_USER_INTERACTION_SYSTEM_PROMPT,
    "tags_query_prompt": PRODUCT_TAGS_QUERY_PROMPT,
}


def get_prompt_config_for_category(category: str | None) -> dict:
    """Resolve the prompt configuration for a given Amazon category.

    Parameters
    ----------
    category : str, optional
        The Amazon category name (e.g., ``"All_Beauty"``).  If ``None`` or
        not found in :data:`CATEGORY_PROMPT_CONFIG`, the generic
        :data:`DEFAULT_PROMPT_CONFIG` is returned.

    Returns
    -------
    dict
        Prompt configuration dictionary with keys ``style``,
        ``user_profile_system_prompt``, ``interaction_system_prompt``,
        and ``tags_query_prompt``.
    """
    if category is None:
        return dict(DEFAULT_PROMPT_CONFIG)

    # Normalize: replace spaces with underscores for lookup
    normalized = category.replace(" ", "_")
    return dict(CATEGORY_PROMPT_CONFIG.get(normalized, DEFAULT_PROMPT_CONFIG))
