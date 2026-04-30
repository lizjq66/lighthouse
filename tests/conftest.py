"""Pytest auto-loaded fixtures and setup.

Loads .env at collection time so tests reading os.environ (notably the
`live` test that gates on ANTHROPIC_API_KEY) see project-local secrets
without needing them in the user's shell environment.
"""

from dotenv import load_dotenv

load_dotenv()
