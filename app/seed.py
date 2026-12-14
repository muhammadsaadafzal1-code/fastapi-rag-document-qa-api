"""Seed documents so a fresh clone can demo /ask immediately.

These are short original summaries written for this project.
"""

SEED_DOCUMENTS: list[dict] = [
    {
        "title": "Python for Backend Development",
        "source": "seed",
        "text": (
            "Python is a high-level programming language widely used for backend "
            "development because of its readable syntax and large ecosystem. "
            "Backend developers use Python to build REST APIs, automate cloud "
            "infrastructure, process data, and integrate machine learning models "
            "into production services. Popular Python web frameworks include "
            "FastAPI, Django, and Flask. Python's package index, PyPI, provides "
            "libraries for databases, authentication, testing, and deployment. "
            "Type hints and tools such as Pydantic help catch errors early and "
            "make large Python codebases easier to maintain."
        ),
    },
    {
        "title": "FastAPI Overview",
        "source": "seed",
        "text": (
            "FastAPI is a modern Python web framework for building APIs quickly "
            "with automatic validation and documentation. It uses Pydantic models "
            "to validate request and response data, so invalid input returns a "
            "clear 422 error instead of crashing the service. FastAPI generates "
            "interactive OpenAPI documentation at the /docs endpoint. It supports "
            "asynchronous endpoints, dependency injection, and background tasks. "
            "FastAPI applications are usually served with Uvicorn, an ASGI server. "
            "Because validation and serialisation are built in, FastAPI is a "
            "popular choice for machine learning APIs that serve model predictions."
        ),
    },
    {
        "title": "Machine Learning Basics",
        "source": "seed",
        "text": (
            "Machine learning is a branch of artificial intelligence where models "
            "learn patterns from data instead of following hand-written rules. "
            "Supervised learning trains on labelled examples, for instance "
            "predicting house prices from size and location, or classifying "
            "emails as spam or not spam. Common algorithms include linear "
            "regression, decision trees, random forests, and gradient boosting. "
            "Scikit-learn is the most popular Python library for classical "
            "machine learning, providing tools for training, evaluation, and "
            "preprocessing. Models should always be evaluated on held-out test "
            "data using metrics such as accuracy, precision, recall, or mean "
            "absolute error, depending on the problem."
        ),
    },
    {
        "title": "Retrieval-Augmented Generation (RAG)",
        "source": "seed",
        "text": (
            "Retrieval-Augmented Generation, or RAG, combines a retrieval system "
            "with a language model so answers can be grounded in a specific "
            "document collection. Documents are first split into chunks, and each "
            "chunk is converted into a vector representation. When a user asks a "
            "question, the system retrieves the chunks most similar to the "
            "question and passes them to the generator as context. RAG reduces "
            "hallucination because the model can cite retrieved sources instead "
            "of relying only on its training data. Retrieval can use dense "
            "embeddings from a neural model, or classic sparse methods such as "
            "TF-IDF with cosine similarity, which work well for keyword-heavy "
            "questions and need no external services."
        ),
    },
    {
        "title": "Django and Django REST Framework",
        "source": "seed",
        "text": (
            "Django is a batteries-included Python web framework that provides an "
            "ORM, authentication, an admin interface, and migrations out of the "
            "box. Django REST Framework adds serializers, viewsets, permissions, "
            "filtering, and pagination for building REST APIs on top of Django. "
            "Django suits larger applications that need user accounts, an admin "
            "panel, and a relational database, while FastAPI suits smaller, "
            "high-performance API services. Both frameworks are widely used for "
            "production backend systems and pair well with PostgreSQL in "
            "deployment and SQLite during development."
        ),
    },
    {
        "title": "AWS for Backend Developers",
        "source": "seed",
        "text": (
            "Amazon Web Services provides cloud infrastructure that backend "
            "developers use to deploy and scale applications. Common services "
            "include EC2 for virtual servers, S3 for object storage, RDS for "
            "managed relational databases, and Lambda for serverless functions. "
            "The boto3 library is the AWS SDK for Python and lets applications "
            "upload files to S3, query DynamoDB, and automate deployments from "
            "code. Good cloud practice includes least-privilege IAM roles, "
            "keeping secrets in environment variables or a secrets manager, and "
            "monitoring logs and metrics so failures are detected quickly."
        ),
    },
]
