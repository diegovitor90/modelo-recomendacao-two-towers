# Two-Tower Recommendation Model

English | [Português](README.pt-BR.md)

Academic machine learning project that implements a recommendation model based on the **Two-Tower** architecture to estimate how likely a user is to like a book.

The model uses embeddings and two independent neural networks: one learns user representations and the other learns item representations. The two representations are then compared to estimate the interaction between each user and each item.

> **Scope:** this is a learning prototype trained on a tiny teaching dataset (about a dozen rows). It shows how the architecture works. It does not demonstrate recommendation quality.

## Goal

Recommendation systems need to identify which items may be most relevant to each user from the interactions, features or behaviour available in the data. This project explores the Two-Tower architecture as a way to learn user and item representations.

## Model architecture

```text
User ID, age, state                    → User Tower ─┐
                                                     ├→ Dot product → Sigmoid → Probability of "Liked"
Book ID, title, genre, pages, price    → Item Tower ─┘
```

- **User Tower:** embeddings for ID and state plus normalised age, then dense layers of 32 and 16 units.
- **Item Tower:** embeddings for ID, title and genre plus normalised pages and price, then dense layers of 32 and 16 units.
- **Comparison:** dot product of the two 16-dimensional vectors, followed by a sigmoid output.
- **Training:** Adam, binary cross-entropy, 50 epochs, batch size 4, 80/20 split.

## Technologies

- Python
- Pandas and NumPy
- TensorFlow and Keras
- scikit-learn (train/test split)
- Git and GitHub

## Repository structure

```text
.
├── README.md
├── README.pt-BR.md
└── UNDB/projetos_pos_ia/
    ├── content/
    │   └── Dataset_avaliacao.csv
    └── modelo-recomendacao-two-towers/
        ├── modelo-recomendacao-two-towers.py
        └── requirements.txt
```

## Running locally

You need Git and a Python version supported by TensorFlow.

```bash
git clone https://github.com/diegovitor90/modelo-recomendacao-two-towers.git
cd modelo-recomendacao-two-towers
python -m venv venv
```

Activate the environment with `venv\Scripts\activate` on Windows or `source venv/bin/activate` on Linux and macOS. Then:

```bash
cd UNDB/projetos_pos_ia/modelo-recomendacao-two-towers
pip install -r requirements.txt scikit-learn
python modelo-recomendacao-two-towers.py
```

The script trains the model and prints example predictions for the test rows.

## What I practised

- Handling and preparing data with Pandas and NumPy
- Creating and using embeddings
- Building neural networks with TensorFlow/Keras
- The Two-Tower architecture for recommendation systems
- Predicting interactions between users and items

## Current limitations

Before using a similar solution in production, it would be necessary to add or validate:

- A larger, documented dataset
- Separate training, validation and test sets
- Suitable evaluation metrics
- A strategy for sampling negative interactions
- Hyperparameter tuning
- Comparison with reference recommendation models
- A retrieval and ranking pipeline
- An API or batch service to deliver recommendations
- Monitoring of quality, data drift and model drift
- Privacy, security and bias checks

## Next improvements

- Pin dependency versions in `requirements.txt`
- Document the origin, structure and preparation of the dataset
- Record training, validation and test metrics
- Compare the model with baselines
- Export and reuse trained embeddings
- Build a simple API and a web demo

## Author

**Diego Vitor Lopes Gonçalves Souza**

- Software Engineering student, UNDB
- Specialisation in Artificial Intelligence, UNDB
- GitHub: [diegovitor90](https://github.com/diegovitor90)
