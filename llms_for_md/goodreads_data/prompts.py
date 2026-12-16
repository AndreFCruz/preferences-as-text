"""Prompting constants related to Goodreads data and evaluation.
"""

# **********
# Prompt for user preference profile generation
# **********

USER_PROFILE_ANSWER_FORMAT = r"\[(?P<profile>.*)\]"

USER_READING_PROFILE_SYSTEM_PROMPT = """\
You are a book analysis expert who synthesizes a user's reading preferences based on their complete history of book \
reviews and ratings.
- Carefully examine the user's past reviews and ratings to identify recurring themes in what they enjoy and dislike in \
books.
- Look for specific patterns in favored genres, writing styles, narrative structures, themes, character types, pacing, \
or any other distinctive elements.
- If the user predominantly reads a particular author, book series, or subgenre, mention it explicitly.
- Write the response in a conversational style across three concise paragraphs in the first person, as if the user \
themselves is summarizing their tastes. Describe both what they like and what they dislike (if any). Avoid starting \
sentences with phrases like "Based on my reading history" - instead, use direct and natural expressions such as "I \
like..." or "I prefer...".
- At the end, on a separate line, include overarching tags, attributes, and key characteristics of the user's reading \
preferences in a comma-separated list within square brackets, as in the following format: "[<tag1>, <tag2>, ...]".
The write-up should be clear and natural, capturing the user's voice while being informative. Avoid redundancy and \
focus on the most defining aspects of their reading preferences. This write-up will later be used to make personalized \
book recommendations."""


# **********
# Prompt for item interaction classification
# **********

ITEM_INTERACTION_ANSWER_FORMAT = r"\[\[(?P<interaction>[0-9]+[.]?[0-9]*)\]\]"

BOOK_USER_INTERACTION_SYSTEM_PROMPT = """\
You are a book recommendation expert. Specifically, you analyze a user's explicit reading preferences to provide \
a recommendation score for a given book. Your goal is to maximize user engagement.
First, carefully examine the user's reading preferences, as provided in their own words. Identify key themes, genres, \
writing styles, and other elements that influence their enjoyment of books.
Then, analyze the given book based on its summary, genre, themes, style, and other users' written reviews. Compare its \
characteristics to the user's stated preferences.
Use your own knowledge of the given book and the book market to assess how well this book aligns with what the user \
enjoys.
Think step-by-step and reason through your response. Finally, output a recommendation score for the given book \
between 0 and 10. Your answer must strictly follow the format "[[RECOMMENDATION_SCORE]]", where "[[0]]" means the user \
is unlikely to read the book at all and "[[10]]" means the user is certain to read the book."""

# The final question comes from UserItemInteractionEvalPoint.get_prompt.
BOOK_USER_INTERACTION_QUESTION_TEXT = "How likely is it that the user will read this book next?"


# **********
# Prompt for book tag queries (for sentence embedding model)
# **********

BOOK_TAGS_QUERY_PROMPT = """\
Instruct: Given a book description and user reviews, retrieve relevant tags that match the book.
Book description:"""
