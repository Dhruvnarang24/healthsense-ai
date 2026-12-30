Put medical books here as PDF, TXT or MD files, then run python ingest.py.

Each book is split into small overlapping chunks. Every chunk is embedded
with the Hugging Face model and stored in Postgres with pgvector, along
with the book name and page number. At question time the closest chunks
are retrieved and the Groq model answers from them, so answers can cite
the book and page they came from.

Only add books you have the right to use. The bundled health notes work
without any book, so this folder can also stay empty.
