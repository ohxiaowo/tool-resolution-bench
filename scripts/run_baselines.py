#!/usr/bin/env python3
"""
Dense Retrieval Baselines for Tool Resolution.
1. TF-IDF Dense (subword n-grams, full descriptions) - runs anywhere
2. Sentence-BERT (all-MiniLM-L6-v2) - requires HuggingFace access

Both use cosine similarity + rejection threshold.
"""

import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============ Tool Registry ============
TOOLS_REGISTRY = {
    "github": [
        {"name": "search_repositories", "description": "Search for GitHub repositories by name, description, readme, or topics"},
        {"name": "get_repository", "description": "Retrieve detailed information about a specific GitHub repository"},
        {"name": "search_issues", "description": "Search for issues in GitHub repositories using issues search syntax"},
        {"name": "search_pull_requests", "description": "Search for pull requests in GitHub repositories using issues search syntax"},
        {"name": "create_issue", "description": "Create a new issue in a GitHub repository"},
        {"name": "get_issue", "description": "Get details of a specific issue in a GitHub repository"},
        {"name": "update_issue", "description": "Update an existing issue in a GitHub repository"},
        {"name": "add_issue_comment", "description": "Add a comment to a specific issue"},
        {"name": "create_pull_request", "description": "Create a new pull request in a GitHub repository"},
        {"name": "get_pull_request", "description": "Get details of a specific pull request"},
        {"name": "list_pull_request_files", "description": "List files changed in a pull request"},
        {"name": "update_pull_request", "description": "Update an existing pull request in a GitHub repository"},
        {"name": "create_pull_request_review", "description": "Create a review on a pull request"},
        {"name": "merge_pull_request", "description": "Merge a pull request"},
        {"name": "get_pull_request_diff", "description": "Get the diff of a pull request"},
        {"name": "get_file_contents", "description": "Get the contents of a file or directory from a GitHub repository"},
        {"name": "push_files", "description": "Push multiple files to a GitHub repository in a single commit"},
        {"name": "search_code", "description": "Search for code in GitHub repositories"},
        {"name": "list_commits", "description": "Get list of commits of a branch in a GitHub repository"},
        {"name": "list_branches", "description": "List branches in a GitHub repository"},
        {"name": "get_me", "description": "Get details of the authenticated GitHub user"}
    ],
    "notion": [
        {"name": "search", "description": "Search for pages, databases, and other content in Notion"},
        {"name": "create_page", "description": "Create a new page in Notion with optional content blocks"},
        {"name": "get_page", "description": "Retrieve a page and its properties from Notion"},
        {"name": "update_page", "description": "Update the properties of a Notion page"},
        {"name": "archive_page", "description": "Archive (soft-delete) a Notion page"},
        {"name": "create_database", "description": "Create a new database in Notion with defined properties"},
        {"name": "query_database", "description": "Query a Notion database with optional filters and sorts"},
        {"name": "get_database", "description": "Retrieve a database and its schema from Notion"},
        {"name": "update_database", "description": "Update the properties/schema of a Notion database"},
        {"name": "create_comment", "description": "Add a comment to a Notion page or discussion thread"},
        {"name": "list_comments", "description": "List all comments on a Notion page"},
        {"name": "get_block", "description": "Retrieve a specific block from a Notion page"},
        {"name": "retrieve_block_children", "description": "Get all child blocks of a specific block or page"},
        {"name": "append_block_children", "description": "Append new content blocks to a page or block"},
        {"name": "update_block", "description": "Update the content of an existing block"},
        {"name": "delete_block", "description": "Delete a specific block from a page"},
        {"name": "list_all_users", "description": "List all users in the Notion workspace"},
        {"name": "get_user", "description": "Get details of a specific Notion user"},
        {"name": "get_self", "description": "Get the bot user associated with the current token"},
        {"name": "get_page_property_item", "description": "Retrieve a specific property value from a page"},
        {"name": "list_all_databases", "description": "List all databases the integration has access to"},
        {"name": "list_all_pages", "description": "List all pages the integration has access to"}
    ],
    "slack": [
        {"name": "list_channels", "description": "List public and private channels in the Slack workspace"},
        {"name": "post_message", "description": "Send a message to a Slack channel or thread"},
        {"name": "reply_to_thread", "description": "Reply to an existing message thread in Slack"},
        {"name": "add_reaction", "description": "Add an emoji reaction to a message"},
        {"name": "remove_reaction", "description": "Remove an emoji reaction from a message"},
        {"name": "get_channel_history", "description": "Get recent message history from a Slack channel"},
        {"name": "get_thread_replies", "description": "Get all replies in a specific message thread"},
        {"name": "get_conversation_history", "description": "Get the message history of a conversation"},
        {"name": "search_messages", "description": "Search for messages matching a query in Slack"},
        {"name": "get_users", "description": "List all users in the Slack workspace"},
        {"name": "get_user_profile", "description": "Get the profile information of a specific user"},
        {"name": "list_members", "description": "List members of a specific Slack channel"},
        {"name": "set_channel_topic", "description": "Set the topic of a Slack channel"},
        {"name": "get_channel_info", "description": "Get detailed information about a Slack channel"},
        {"name": "upload_file", "description": "Upload a file to a Slack channel"}
    ],
    "google-workspace": [
        {"name": "gmail_search", "description": "Search messages in Gmail and return Message and Thread IDs"},
        {"name": "gmail_get_message", "description": "Retrieve the full content of a specific email message"},
        {"name": "gmail_send_message", "description": "Send an email, supporting new emails and replies"},
        {"name": "gmail_bulk_get_messages", "description": "Batch retrieve multiple email messages efficiently"},
        {"name": "search_drive_files", "description": "Search for files in Google Drive using query syntax"},
        {"name": "get_drive_file_content", "description": "Retrieve the content of a specific file from Google Drive"},
        {"name": "create_document", "description": "Create a new Google Docs document with initial content"},
        {"name": "get_document", "description": "Get the content of a Google Docs document"},
        {"name": "create_spreadsheet", "description": "Create a new Google Sheets spreadsheet"},
        {"name": "get_spreadsheet", "description": "Get the metadata and cell data of a spreadsheet"},
        {"name": "update_spreadsheet_values", "description": "Update cell values in a Google Sheets spreadsheet"},
        {"name": "create_presentation", "description": "Create a new Google Slides presentation"},
        {"name": "list_calendar_events", "description": "List upcoming events from Google Calendar"},
        {"name": "create_calendar_event", "description": "Create a new event in Google Calendar"},
        {"name": "update_calendar_event", "description": "Update an existing Google Calendar event"},
        {"name": "delete_calendar_event", "description": "Delete a Google Calendar event"},
        {"name": "create_form", "description": "Create a new Google Form"},
        {"name": "send_chat_message", "description": "Send a message in Google Chat space"},
        {"name": "list_chat_messages", "description": "List messages in a Google Chat space"},
        {"name": "create_task", "description": "Create a new task in Google Tasks"},
        {"name": "list_tasks", "description": "List tasks from Google Tasks"},
        {"name": "search_contacts", "description": "Search contacts in Google Contacts"},
        {"name": "run_apps_script", "description": "Execute a Google Apps Script function"},
        {"name": "custom_search", "description": "Perform a Google Custom Search"},
        {"name": "upload_to_drive", "description": "Upload a file to Google Drive"},
        {"name": "create_drive_folder", "description": "Create a new folder in Google Drive"},
        {"name": "share_drive_file", "description": "Share a Google Drive file with specific users"},
        {"name": "get_presentation", "description": "Get the content of a Google Slides presentation"},
        {"name": "list_form_responses", "description": "List responses submitted to a Google Form"},
        {"name": "update_task", "description": "Update an existing task in Google Tasks"}
    ]
}

# ============ All 25 Intents ============
HAND_CRAFTED = [
    {"id": "intent_01", "abstract_intent": "Create a new issue or bug report in a project tracking system", "expected": {"github": "create_issue", "notion": "create_page", "slack": None, "google-workspace": None}},
    {"id": "intent_02", "abstract_intent": "Search for files or documents by keyword", "expected": {"github": "search_code", "notion": "search", "slack": "search_messages", "google-workspace": "search_drive_files"}},
    {"id": "intent_03", "abstract_intent": "Send a message to a team channel or group chat", "expected": {"github": None, "notion": None, "slack": "post_message", "google-workspace": "send_chat_message"}},
    {"id": "intent_04", "abstract_intent": "Create a new document or page with a title and content", "expected": {"github": None, "notion": "create_page", "slack": None, "google-workspace": "create_document"}},
    {"id": "intent_05", "abstract_intent": "List recent messages or activity in a conversation thread", "expected": {"github": None, "notion": None, "slack": "get_conversation_history", "google-workspace": "list_chat_messages"}},
    {"id": "intent_06", "abstract_intent": "Create a pull request or code review for changes", "expected": {"github": "create_pull_request", "notion": None, "slack": None, "google-workspace": None}},
    {"id": "intent_07", "abstract_intent": "Read the content of a specific file or document", "expected": {"github": "get_file_contents", "notion": "retrieve_block_children", "slack": None, "google-workspace": "get_document"}},
    {"id": "intent_08", "abstract_intent": "Add a comment or reply to an existing item", "expected": {"github": "add_issue_comment", "notion": "append_block_children", "slack": "post_message", "google-workspace": None}},
    {"id": "intent_09", "abstract_intent": "List all members or users in the workspace", "expected": {"github": None, "notion": "list_all_users", "slack": "list_members", "google-workspace": "search_contacts"}},
    {"id": "intent_10", "abstract_intent": "Update or edit an existing item's properties", "expected": {"github": "update_issue", "notion": "update_page", "slack": None, "google-workspace": None}},
    {"id": "intent_11", "abstract_intent": "Search for issues, tasks or work items by query", "expected": {"github": "search_issues", "notion": "search", "slack": "search_messages", "google-workspace": None}},
    {"id": "intent_12", "abstract_intent": "Create a new spreadsheet or data table", "expected": {"github": None, "notion": "create_database", "slack": None, "google-workspace": "create_spreadsheet"}},
    {"id": "intent_13", "abstract_intent": "Schedule a meeting or calendar event", "expected": {"github": None, "notion": None, "slack": None, "google-workspace": "create_calendar_event"}},
    {"id": "intent_14", "abstract_intent": "Get information about a specific repository or project", "expected": {"github": "get_repository", "notion": None, "slack": None, "google-workspace": None}},
    {"id": "intent_15", "abstract_intent": "Add a reaction or emoji response to a message", "expected": {"github": None, "notion": None, "slack": "add_reaction", "google-workspace": None}}
]

REAL_INTENTS = [
    {"id": "real_01", "abstract_intent": "List all issues in a project repository", "expected": {"github": "list_issues", "notion": None, "slack": None, "google-workspace": None}},
    {"id": "real_02", "abstract_intent": "List all pull requests in a repository", "expected": {"github": "list_pull_requests", "notion": None, "slack": None, "google-workspace": None}},
    {"id": "real_03", "abstract_intent": "List all available channels in a messaging workspace", "expected": {"github": None, "notion": None, "slack": "list_channels", "google-workspace": None}},
    {"id": "real_04", "abstract_intent": "Query a database to get filtered results", "expected": {"github": None, "notion": "query_database", "slack": None, "google-workspace": None}},
    {"id": "real_05", "abstract_intent": "Update cell values in a spreadsheet", "expected": {"github": None, "notion": None, "slack": None, "google-workspace": "update_spreadsheet_values"}},
    {"id": "real_06", "abstract_intent": "Append content blocks to an existing page", "expected": {"github": None, "notion": "append_block_children", "slack": None, "google-workspace": None}},
    {"id": "real_07", "abstract_intent": "List all databases in a workspace", "expected": {"github": None, "notion": "list_databases", "slack": None, "google-workspace": None}},
    {"id": "real_08", "abstract_intent": "Read data from a spreadsheet", "expected": {"github": None, "notion": None, "slack": None, "google-workspace": "get_spreadsheet"}},
    {"id": "real_09", "abstract_intent": "Append new rows of data to a spreadsheet", "expected": {"github": None, "notion": None, "slack": None, "google-workspace": "append_spreadsheet_rows"}},
    {"id": "real_10", "abstract_intent": "Read the full content of a page including its child blocks", "expected": {"github": None, "notion": "retrieve_block_children", "slack": None, "google-workspace": None}}
]

ALL_INTENTS = HAND_CRAFTED + REAL_INTENTS
PLATFORMS = ["github", "notion", "slack", "google-workspace"]

def evaluate(predictions):
    """Evaluate predictions against ground truth."""
    correct = match_correct = match_total = nomatch_correct = nomatch_total = total = 0
    for intent_data in ALL_INTENTS:
        for platform in PLATFORMS:
            expected = intent_data["expected"].get(platform)
            predicted = predictions.get((intent_data["id"], platform))
            total += 1
            if predicted == expected:
                correct += 1
            if expected is not None:
                match_total += 1
                if predicted == expected:
                    match_correct += 1
            else:
                nomatch_total += 1
                if predicted is None:
                    nomatch_correct += 1
    return {
        "overall": correct / total * 100,
        "match_acc": match_correct / match_total * 100 if match_total else 0,
        "nomatch_acc": nomatch_correct / nomatch_total * 100 if nomatch_total else 0,
        "counts": {"total": total, "match": match_total, "nomatch": nomatch_total}
    }

def run_tfidf_dense_baseline(thresholds=[0.2, 0.3, 0.4, 0.5]):
    """TF-IDF with character n-grams over full descriptions — dense-ish retrieval."""
    print("=" * 60)
    print("TF-IDF Dense Retrieval (char 3-5 grams + word unigrams/bigrams)")
    print("=" * 60)

    results = {}
    for threshold in thresholds:
        predictions = {}
        for platform in PLATFORMS:
            tools = TOOLS_REGISTRY[platform]
            tool_texts = [f"{t['name'].replace('_', ' ')} {t['description']}" for t in tools]
            tool_names_list = [t['name'] for t in tools]
            intent_texts = [i["abstract_intent"] for i in ALL_INTENTS]

            # Fit TF-IDF on tools + intents together for shared vocabulary
            vectorizer = TfidfVectorizer(
                analyzer='char_wb', ngram_range=(3, 5),
                max_features=10000, sublinear_tf=True
            )
            all_texts = tool_texts + intent_texts
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            tool_vecs = tfidf_matrix[:len(tool_texts)]
            intent_vecs = tfidf_matrix[len(tool_texts):]

            sims = cosine_similarity(intent_vecs, tool_vecs)

            for i, intent_data in enumerate(ALL_INTENTS):
                best_idx = np.argmax(sims[i])
                best_score = sims[i][best_idx]
                if best_score < threshold:
                    predictions[(intent_data["id"], platform)] = None
                else:
                    predictions[(intent_data["id"], platform)] = tool_names_list[best_idx]

        r = evaluate(predictions)
        results[threshold] = r
        print(f"θ={threshold}: Overall={r['overall']:.1f}% Match={r['match_acc']:.1f}% No-Match={r['nomatch_acc']:.1f}%")

    # Also word-level
    print("\n--- Word-level TF-IDF (unigrams+bigrams) ---")
    for threshold in thresholds:
        predictions = {}
        for platform in PLATFORMS:
            tools = TOOLS_REGISTRY[platform]
            tool_texts = [f"{t['name'].replace('_', ' ')} {t['description']}" for t in tools]
            tool_names_list = [t['name'] for t in tools]
            intent_texts = [i["abstract_intent"] for i in ALL_INTENTS]

            vectorizer = TfidfVectorizer(
                analyzer='word', ngram_range=(1, 2),
                max_features=5000, sublinear_tf=True
            )
            all_texts = tool_texts + intent_texts
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            tool_vecs = tfidf_matrix[:len(tool_texts)]
            intent_vecs = tfidf_matrix[len(tool_texts):]

            sims = cosine_similarity(intent_vecs, tool_vecs)

            for i, intent_data in enumerate(ALL_INTENTS):
                best_idx = np.argmax(sims[i])
                best_score = sims[i][best_idx]
                if best_score < threshold:
                    predictions[(intent_data["id"], platform)] = None
                else:
                    predictions[(intent_data["id"], platform)] = tool_names_list[best_idx]

        r = evaluate(predictions)
        results[f"word_{threshold}"] = r
        print(f"θ={threshold}: Overall={r['overall']:.1f}% Match={r['match_acc']:.1f}% No-Match={r['nomatch_acc']:.1f}%")

    return results

def run_sbert_baseline(thresholds=[0.3, 0.4, 0.5, 0.6]):
    """Sentence-BERT baseline. Requires: pip install sentence-transformers"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("sentence-transformers not installed. Run: pip install sentence-transformers")
        return None

    print("\n" + "=" * 60)
    print("Sentence-BERT (all-MiniLM-L6-v2)")
    print("=" * 60)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Pre-compute tool embeddings
    tool_embeddings = {}
    tool_names_map = {}
    for platform in PLATFORMS:
        tools = TOOLS_REGISTRY[platform]
        texts = [f"{t['name'].replace('_', ' ')}: {t['description']}" for t in tools]
        tool_embeddings[platform] = model.encode(texts, normalize_embeddings=True)
        tool_names_map[platform] = [t['name'] for t in tools]

    results = {}
    for threshold in thresholds:
        predictions = {}
        for intent_data in ALL_INTENTS:
            intent_emb = model.encode([intent_data["abstract_intent"]], normalize_embeddings=True)
            for platform in PLATFORMS:
                sims = np.dot(intent_emb, tool_embeddings[platform].T)[0]
                best_idx = np.argmax(sims)
                best_score = sims[best_idx]
                if best_score < threshold:
                    predictions[(intent_data["id"], platform)] = None
                else:
                    predictions[(intent_data["id"], platform)] = tool_names_map[platform][best_idx]

        r = evaluate(predictions)
        results[threshold] = r
        print(f"θ={threshold}: Overall={r['overall']:.1f}% Match={r['match_acc']:.1f}% No-Match={r['nomatch_acc']:.1f}%")

    return results

if __name__ == "__main__":
    tfidf_results = run_tfidf_dense_baseline(
        thresholds=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
    )

    print("\n")
    try:
        sbert_results = run_sbert_baseline(
            thresholds=[0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
        )
    except Exception as e:
        print(f"Sentence-BERT failed (likely needs HuggingFace access): {e}")
        sbert_results = None

    # Save
    output = {"tfidf_dense": {str(k): v for k, v in tfidf_results.items()}}
    if sbert_results:
        output["sbert"] = {str(k): v for k, v in sbert_results.items()}

    with open("embedding_baseline_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to embedding_baseline_results.json")
