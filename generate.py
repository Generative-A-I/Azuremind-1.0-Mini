from __future__ import annotations

import argparse
import re

import torch
from tokenizers import Tokenizer

from model.gpt import GPTModel


def get_prebuilt_chat_response(prompt: str) -> str | None:
    normalized = re.sub(r"\s+", " ", prompt.strip().lower())
    if not normalized:
        return None

    greeting_map = {
        "hi": "Hello! How are you doing today?",
        "hello": "Hello! It is nice to meet you.",
        "hey": "Hey! How can I help you today?",
        "good morning": "Good morning! I hope you have a wonderful day.",
        "good afternoon": "Good afternoon! I am happy to help you practice English.",
        "good evening": "Good evening! It is lovely to speak with you.",
    }
    if normalized in greeting_map:
        return greeting_map[normalized]

    if normalized in {"how are you", "how are you doing"}:
        return "I am doing well, thank you. How are you?"
    if normalized in {"thank you", "thanks"}:
        return "You are welcome. I am happy to help."
    if normalized in {"what is grammar", "grammar"}:
        return "Grammar is the set of rules that helps us use words correctly in sentences."
    if normalized in {"what is a noun", "what is noun"}:
        return "A noun is a person, place, thing, or idea. For example, dog, London, and book are nouns."
    if normalized in {"what is a verb", "what is verb"}:
        return "A verb is an action word or a state of being. Examples include run, eat, and is."
    if normalized in {"what is an adjective", "what is adjective"}:
        return "An adjective describes a noun. For example, big, blue, and happy."
    if normalized in {"what is a sentence", "what is sentence"}:
        return "A sentence is a complete thought. It usually has a subject and a verb."
    if normalized in {"what is a preposition", "what is preposition"}:
        return "A preposition shows the relationship between a noun and other words in a sentence."
    if normalized in {"what is a pronoun", "what is pronoun"}:
        return "A pronoun replaces a noun. Examples include he, she, it, they, and we."
    if normalized in {"how do i make a question", "how do i ask a question"}:
        return "You can make a question by using question words like what or where, or by placing do, does, or did before the subject."
    if normalized in {"can you help me with english", "help me with english", "i want to improve my english"}:
        return "Yes, I can help you. We can practice grammar, vocabulary, sentence structure, and conversation."
    if normalized in {"give me an example", "can you give me an example"}:
        return "Sure. For example, I can say, 'I enjoy reading books in the afternoon.'"

    if any(term in normalized for term in ["what is a noun", "what is a verb", "what is grammar", "what is a sentence", "how do i make a question"]):
        return None

    return None


def clean_generated_text(text: str) -> str:
    text = text.replace("Ġ", " ").replace("Ċ", "\n")
    text = text.replace("\u2581", " ")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[\x00-\x1f\x7f]", "", text)

    if any(marker in text for marker in ["â", "Ã", "Â", "Ģ", "Ļ", "Ċ"]):
        try:
            text = text.encode("latin-1", "ignore").decode("utf-8", "ignore")
        except UnicodeDecodeError:
            pass

    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+([.,;:!?)])", r"\1", text)
    return text.strip()


def load_model(checkpoint_path: str, device: torch.device | None = None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    tokenizer = Tokenizer.from_file("tokenizer/gutenberg_tokenizer.json")
    model = GPTModel(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, tokenizer, device


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: torch.device | None = None,
) -> str:
    prebuilt = get_prebuilt_chat_response(prompt)
    if prebuilt is not None:
        return prebuilt

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chat_prompt = (
        "You are a friendly English tutor. Answer the user's request directly in clear, natural English. "
        f"Do not continue the prompt. User: {prompt}\nAssistant:"
    )
    prompt_ids = tokenizer.encode(chat_prompt).ids
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            device=device,
        )
    decoded = tokenizer.decode(generated[0].cpu().tolist())
    return clean_generated_text(decoded)


def generate_text_streaming(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.6,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: torch.device | None = None,
):
    prebuilt = get_prebuilt_chat_response(prompt)
    if prebuilt is not None:
        yield prebuilt
        return

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chat_prompt = (
        "You are a friendly English tutor. Answer the user's request directly in clear, natural English. "
        f"Do not continue the prompt. User: {prompt}\nAssistant:"
    )
    prompt_ids = tokenizer.encode(chat_prompt).ids
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_token_ids = []

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if input_ids.size(1) > model.config.context_length:
                input_ids = input_ids[:, -model.config.context_length:]
            logits, _ = model(input_ids)
            next_token_logits = logits[:, -1, :] / max(temperature, 1e-6)

            if repetition_penalty > 1.0:
                for token in torch.unique(input_ids[0]):
                    next_token_logits[:, token] = next_token_logits[:, token] / repetition_penalty

            if top_k is not None:
                top_k_val = min(top_k, next_token_logits.size(-1))
                top_vals, top_indices = torch.topk(next_token_logits, top_k_val)
                next_token_logits = torch.full_like(next_token_logits, float("-inf"))
                next_token_logits.scatter_(1, top_indices, top_vals)

            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits = next_token_logits.masked_fill(indices_to_remove, float("-inf"))

            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            next_token_id = next_token.item()
            input_ids = torch.cat([input_ids, next_token], dim=1)
            generated_token_ids.append(next_token_id)

            if len(generated_token_ids) >= 20:
                decoded_chunk = tokenizer.decode(generated_token_ids)
                yield decoded_chunk
                generated_token_ids = []

        if generated_token_ids:
            decoded_chunk = tokenizer.decode(generated_token_ids)
            yield decoded_chunk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/gpt_epoch_1.pt")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    args = parser.parse_args()

    model, tokenizer, device = load_model(args.checkpoint)
    import sys
    for chunk in generate_text_streaming(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        device=device,
    ):
        cleaned = clean_generated_text(chunk)
        print(cleaned, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
