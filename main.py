import argparse
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta , UTC
from decimal import Decimal

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sqlalchemy import create_engine, text
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

# ============================================================
# LOAD ENV VARIABLES
# ============================================================

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

DATABASE_URL = (
    f"mysql+pymysql://"
    f"{os.getenv('DB_USER')}:"
    f"{os.getenv('DB_PASSWORD')}@"
    f"{os.getenv('DB_HOST')}:"
    f"{os.getenv('DB_PORT')}/"
    f"{os.getenv('DB_NAME')}"
)

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small"
)

SIMILARITY_THRESHOLD = float(
    os.getenv("SIMILARITY_THRESHOLD", "0.85")
)

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))

# ============================================================
# LOGGING
# ============================================================

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/sentiment_pipeline.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# ============================================================
# DATABASE ENGINE
# ============================================================

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=3600,
    future=True
)

# ============================================================
# OPENAI CLIENT
# ============================================================

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# ============================================================
# TEXT CLEANING
# ============================================================


def clean_text(text_value: str) -> str:
    if not text_value:
        return ""

    text_value = re.sub(r'<[^>]+>', ' ', text_value)
    text_value = re.sub(r'http\S+', ' ', text_value)
    text_value = re.sub(r'\s+', ' ', text_value)

    return text_value.strip()

# ============================================================
# SCORE VALIDATION
# ============================================================


def clamp_score(value, minimum=0.0, maximum=1.0):
    try:
        value = float(value)
    except Exception:
        return minimum

    return max(min(value, maximum), minimum)


def clamp_sentiment_score(value):
    try:
        value = float(value)
    except Exception:
        return 0.0

    return max(min(value, 1.0), -1.0)

# ============================================================
# COSINE SIMILARITY
# ============================================================


def cosine_similarity(vector_1, vector_2):
    vector_1 = np.array(vector_1)
    vector_2 = np.array(vector_2)

    denominator = (
        np.linalg.norm(vector_1) * np.linalg.norm(vector_2)
    )

    if denominator == 0:
        return 0.0

    return np.dot(vector_1, vector_2) / denominator

# ============================================================
# FETCH ACTIVE PROMPT
# ============================================================


def get_active_prompt():
    query = text("""
        SELECT
            id,
            version,
            prompt_text
        FROM llm_prompts
        WHERE is_active = 1
        LIMIT 1
    """)

    with engine.connect() as connection:
        result = connection.execute(query).mappings().first()

    if not result:
        raise Exception(
            "No active prompt found in llm_prompts table"
        )

    return result

# ============================================================
# FETCH UNPROCESSED TICKETS
# ============================================================


def fetch_unprocessed_tickets():
    query = text("""
        SELECT *
        FROM ticket_sentiments
        WHERE sentiment_polarity IS NULL
        AND retry_count < 3
        ORDER BY ticket_created_at ASC
        LIMIT :batch_size
    """)

    with engine.connect() as connection:
        results = connection.execute(
            query,
            {
                "batch_size": BATCH_SIZE
            }
        ).mappings().all()

    return results

# ============================================================
# GENERATE EMBEDDING
# ============================================================


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10)
)
def generate_embedding(text_input: str):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text_input
    )

    return response.data[0].embedding

# ============================================================
# REPEAT COMPLAINT DETECTION
# ============================================================


def is_repeat_complaint(current_ticket, current_embedding):
    submitter_email = current_ticket.get(
        "ticket_submitter_email"
    )

    if not submitter_email:
        return False

    query = text("""
        SELECT
            id,
            subject,
            first_message,
            help_topic
        FROM ticket_sentiments
        WHERE ticket_submitter_email = :email
        AND ticket_created_at >= :date_limit
        AND id != :current_id
        AND sentiment_polarity IS NOT NULL
        AND processing_failed = 0
    """)

    date_limit = datetime.now(UTC) - timedelta(days=30)

    with engine.connect() as connection:
        previous_tickets = connection.execute(
            query,
            {
                "email": submitter_email,
                "date_limit": date_limit,
                "current_id": current_ticket["id"]
            }
        ).mappings().all()

    for previous_ticket in previous_tickets:
        previous_text = clean_text(
            f"""
            Subject: {previous_ticket.get('subject', '')}

            Help Topic:
            {previous_ticket.get('help_topic', '')}

            Message:
            {previous_ticket.get('first_message', '')}
            """
        )

        if not previous_text:
            continue

        previous_embedding = generate_embedding(previous_text)

        similarity_score = cosine_similarity(
            current_embedding,
            previous_embedding
        )

        if similarity_score >= SIMILARITY_THRESHOLD:
            logger.info(
                f"Repeat complaint detected for "
                f"ticket_id={current_ticket['ticket_id']} "
                f"with similarity={similarity_score:.3f}"
            )

            return True

    return False

# ============================================================
# SENTIMENT ANALYSIS
# ============================================================


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10)
)
def analyze_sentiment(prompt_text, ticket_text):
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": prompt_text
            },
            {
                "role": "user",
                "content": ticket_text
            }
        ]
    )

    return response.choices[0].message.content

# ============================================================
# UPDATE SENTIMENT TABLE
# ============================================================


def update_ticket_sentiment(ticket_id, payload):
    query = text("""
        UPDATE ticket_sentiments
        SET
            primary_emotion = :primary_emotion,
            sentiment_polarity = :sentiment_polarity,
            sentiment_score = :sentiment_score,
            intensity_level = :intensity_level,
            frustration_score = :frustration_score,
            anger_score = :anger_score,
            appreciation_score = :appreciation_score,
            anxiety_score = :anxiety_score,
            urgency_score = :urgency_score,
            confusion_score = :confusion_score,
            is_repeat_complaint = :is_repeat_complaint,
            tone = :tone,
            language_intensity = :language_intensity,
            contains_profanity = :contains_profanity,
            raw_llm_response = :raw_llm_response,
            prompt_version = :prompt_version,
            analysis_timestamp = :analysis_timestamp,
            processing_latency_ms = :processing_latency_ms,
            processing_failed = 0,
            processing_error = NULL,
            updated_at = NOW()
        WHERE id = :ticket_id
    """)

    with engine.begin() as connection:
        connection.execute(
            query,
            payload | {
                "ticket_id": ticket_id
            }
        )

# ============================================================
# MARK FAILED TICKET
# ============================================================


def mark_ticket_failed(ticket_id, error_message):
    query = text("""
        UPDATE ticket_sentiments
        SET
            processing_failed = 1,
            retry_count = retry_count + 1,
            processing_error = :error_message,
            updated_at = NOW()
        WHERE id = :ticket_id
    """)

    with engine.begin() as connection:
        connection.execute(
            query,
            {
                "ticket_id": ticket_id,
                "error_message": error_message[:2000]
            }
        )

# ============================================================
# PROCESS SINGLE TICKET
# ============================================================


def process_ticket(ticket, active_prompt):
    start_time = time.time()

    ticket_text = clean_text(
        f"""
        Subject: {ticket.get('subject', '')}

        Help Topic:
        {ticket.get('help_topic', '')}

        Message:
        {ticket.get('first_message', '')}
        """
    )

    if not ticket_text:
        logger.warning(
            f"Skipping empty ticket ID {ticket['id']}"
        )
        return

    logger.info(
        f"LLM INPUT | ticket_id={ticket['ticket_id']} | "
        f"text={ticket_text[:1000]}"
    )

    current_embedding = generate_embedding(ticket_text)

    repeat_complaint = is_repeat_complaint(
        ticket,
        current_embedding
    )

    raw_response = analyze_sentiment(
        active_prompt["prompt_text"],
        ticket_text
    )

    parsed_response = json.loads(raw_response)

    processing_latency_ms = int(
        (time.time() - start_time) * 1000
    )

    payload = {
        "primary_emotion": parsed_response.get(
            "primary_emotion"
        ),
        "sentiment_polarity": parsed_response.get(
            "sentiment_polarity"
        ),
        "sentiment_score": Decimal(
            str(
                clamp_sentiment_score(
                    parsed_response.get(
                        "sentiment_score",
                        0
                    )
                )
            )
        ),
        "intensity_level": parsed_response.get(
            "intensity_level"
        ),
        "frustration_score": Decimal(
            str(
                clamp_score(
                    parsed_response.get(
                        "frustration_score",
                        0
                    )
                )
            )
        ),
        "anger_score": Decimal(
            str(
                clamp_score(
                    parsed_response.get(
                        "anger_score",
                        0
                    )
                )
            )
        ),
        "appreciation_score": Decimal(
            str(
                clamp_score(
                    parsed_response.get(
                        "appreciation_score",
                        0
                    )
                )
            )
        ),
        "anxiety_score": Decimal(
            str(
                clamp_score(
                    parsed_response.get(
                        "anxiety_score",
                        0
                    )
                )
            )
        ),
        "urgency_score": Decimal(
            str(
                clamp_score(
                    parsed_response.get(
                        "urgency_score",
                        0
                    )
                )
            )
        ),
        "confusion_score": Decimal(
            str(
                clamp_score(
                    parsed_response.get(
                        "confusion_score",
                        0
                    )
                )
            )
        ),
        "is_repeat_complaint": repeat_complaint,
        "tone": parsed_response.get("tone"),
        "language_intensity": parsed_response.get(
            "language_intensity"
        ),
        "contains_profanity": bool(
            parsed_response.get(
                "contains_profanity",
                False
            )
        ),
        "raw_llm_response": json.dumps(parsed_response),
        "prompt_version": active_prompt["version"],
        "analysis_timestamp": datetime.now(UTC),
        "processing_latency_ms": processing_latency_ms
    }

    update_ticket_sentiment(ticket["id"], payload)

    logger.info(
        f"Processed ticket_id={ticket['ticket_id']} | "
        f"sentiment={payload['sentiment_polarity']}"
    )

# ============================================================
# MAIN
# ============================================================


def _process_ticket_batch(tickets, active_prompt) -> tuple[int, int]:
    """Process one batch; returns (success_count, failure_count)."""
    success_count = 0
    failure_count = 0

    for ticket in tqdm(tickets):
        try:
            process_ticket(ticket, active_prompt)
            success_count += 1
        except Exception as exception:
            error_message = str(exception)
            failure_count += 1
            logger.exception(
                f"Failed processing ticket ID "
                f"{ticket['id']}: {error_message}"
            )
            mark_ticket_failed(ticket["id"], error_message)

    return success_count, failure_count


def main(*, drain_all: bool = False) -> None:
    """
    Run sentiment analysis for rows in ticket_sentiments where
    sentiment_polarity IS NULL (and retry_count < 3).

    drain_all=False: one batch (up to BATCH_SIZE tickets).
    drain_all=True: repeat batches until queue is empty (for nightly cron).
    """
    logger.info(
        "Starting sentiment analysis pipeline (drain_all=%s, batch_size=%s)",
        drain_all,
        BATCH_SIZE,
    )

    active_prompt = get_active_prompt()
    logger.info("Using prompt version: %s", active_prompt["version"])

    total_success = 0
    total_failed = 0
    batch_number = 0

    while True:
        batch_number += 1
        tickets = fetch_unprocessed_tickets()
        batch_size = len(tickets)

        if not tickets:
            if batch_number == 1:
                logger.info("No unprocessed tickets found")
            break

        logger.info(
            "Batch %s: processing %s ticket(s)",
            batch_number,
            batch_size,
        )

        success_count, failure_count = _process_ticket_batch(tickets, active_prompt)
        total_success += success_count
        total_failed += failure_count

        if not drain_all or batch_size < BATCH_SIZE:
            break

    logger.info(
        "Sentiment analysis pipeline completed "
        "(success=%s, failed=%s, batches=%s)",
        total_success,
        total_failed,
        batch_number,
    )

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fill sentiment columns for ticket_sentiments rows pending analysis."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process every pending ticket (repeat batches until queue is empty).",
    )
    args = parser.parse_args()
    main(drain_all=args.all)

