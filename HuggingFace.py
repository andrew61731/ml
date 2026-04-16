from transformers import pipeline

classifier=pipeline("sentiment-analysis")

test_sentences=[
    'Win a free mobile now',
    'I am very happy with this service'
]

for text in test_sentences:
  result=classifier(text)
  print("Text:",text)
  print("Prediction:",result)
  print()