# Decoupled Lightweight Public Repository Architecture

## Status
Accepted

## Context
Public portfolio repositories must clone in under 5 seconds and adhere to GitHub's 100MB file limit while allowing recruiters and engineers to verify the pipeline effortlessly.

## Decision
All heavy pre-trained weights and raw competition datasets are decoupled to Kaggle/Hugging Face storage, retaining only modular code, Makefile runners, and lightweight configs.

## Consequences
- Repository size kept under 10MB.
- 1-command `make run` reproducible pipeline managed with `uv`.
- Full compliance with GitHub storage best practices and public portfolio standards.
