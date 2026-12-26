<p align="center"><img src=".github/icon.svg" width="96" height="96" alt="Questions-CS50AI icon"></p>

<div align="center">

# Questions

**An AI that answers questions from a set of text documents.**

</div>

Coursework: the *Questions* project of Harvard's [CS50 AI](https://cs50.harvard.edu/ai/).

## How it works

1. **Document retrieval:** ranks the documents by tf-idf for the words in your question.
2. **Passage retrieval:** splits the top documents into sentences.
3. **Answer:** returns the sentence with the highest total inverse document frequency, breaking ties by query term density.

## How to run

```sh
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ('punkt', 'punkt_tab', 'stopwords')]"
python questions.py corpus
```

## Credits

- Course starter code: the program skeleton, `main` and the documents in `corpus/`.
- Mine: `load_files`, `tokenize`, `compute_idfs`, `top_files`, `top_sentences` and `count_words`.
