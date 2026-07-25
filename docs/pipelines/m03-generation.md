# m03 Generation

## Workflow

```text
GenerationRequest
-> s01_prompt
-> s02_generation
-> s03_citation
-> GenerationResult
```

## s01 Prompt

Input: `GenerationRequest`
Output: prompt string

### `DefaultPromptBuilder`

- Combine query and selected context.
- Add grounding instructions.
- Define the expected answer behavior.
- Keep the prompt strategy separate from the model provider.
- Do not call OpenAI.

The initial prompt template may live directly beside this implementation.

## s02 Generation

Input: prompt string
Output: answer string

### `OpenAIGenerator`

- Use the configured OpenAI generation model.
- Return answer text only.
- Do not search ChromaDB.
- Do not create source identity from model output.
- Do not expose raw SDK responses to the pipeline.

OpenAI is the first provider. Add OpenRouter or local generation files only when those
providers are actually implemented.

The Generate sidebar step exposes the generation model as runtime configuration,
initialized from `OPENAI_GENERATION_MODEL`. Changing the model invalidates Generate and
Build Citations while preserving the current prompt.

## s03 Citation

Input: `SelectedContext`
Output: `list[Citation]`

### `DefaultCitationBuilder`

- Build citations from chunk provenance.
- Include document ID and chunk ID.
- Include page number when available.
- Read canonical identity and page provenance from LangChain `Document` metadata through
  the shared typed accessors.
- Do not call OpenAI.

The pipeline combines:

```text
answer string + citations -> GenerationResult
```

Prompt construction, generation and citation construction are independently executable.
The final `GenerationResult` is assembled after the citation step completes.

`Run Generation` prepends Retrieval when selected context is missing and also prepends
Indexing when the index is missing. It then executes the full Generation group and stops
at the first failed step.
