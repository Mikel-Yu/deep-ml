class CharTokenizer:
    def __init__(self, text: str):
        """
        Build a character-level tokenizer from the input text.
        
        Args:
            text: A string used to build the vocabulary.
        """
        # Your code here
        special_tokens = ['<BOS>', '<EOS>']
        chars = sorted(list(set(text)))
        vocab = special_tokens + chars
        
        self.vocab_size = len(vocab)
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for i, ch in enumerate(vocab)}

    def encode(self, text: str) -> list:
        """
        Encode a string into a list of token indices.
        
        Args:
            text: The string to encode.
        Returns:
            List of integer indices.
        """
        # Your code here
        encoded = [self.stoi[c] for c in text]
        return [self.stoi['<BOS>']] + encoded + [self.stoi['<EOS>']]

    def decode(self, indices: list) -> str:
        """
        Decode a list of token indices back into a string.
        
        Args:
            indices: List of integer indices.
        Returns:
            Decoded string.
        """
        # Your code here
        chars = [
            self.itos[i] for i in indices 
        ]
        return "".join(chars)