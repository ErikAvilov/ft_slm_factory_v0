class LabelTrie:
    def __init__(self, tokenizer, labels, prefix=""):
        self.end = tokenizer.eos_token_id
        children = {}
        for label in labels:
            ids = tuple(tokenizer.encode(prefix + label, add_special_tokens=False))
            for i, token in enumerate(ids):
                children.setdefault(ids[:i], set()).add(token)
            children.setdefault(ids, set()).add(self.end)
        self.children = {node: sorted(tokens) for node, tokens in children.items()}

    def allowed_tokens_fn(self, prompt_length):
        def allowed(batch_id, input_ids):
            generated = tuple(input_ids[prompt_length:].tolist())
            return self.children.get(generated, [self.end])
        return allowed
