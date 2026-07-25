# Architecture Documentation

This documentation describes the local modular RAG visualizer scaffold.

## Architecture

1. [Overview](architecture/overview.md)
2. [Canonical Data Models](architecture/data-models.md)
3. [Module Contracts](architecture/contracts.md)

## Pipelines

1. [m01 Indexing](pipelines/m01-indexing.md)
2. [m02 Retrieval](pipelines/m02-retrieval.md)
3. [m03 Generation](pipelines/m03-generation.md)
4. [Orchestration and Cache](pipelines/orchestration-cache.md)

## Development

1. [Adding a Component](development/adding-component.md)

The project is a modular monolith running locally in one Streamlit process.
Folder prefixes reflect pipeline execution order.
