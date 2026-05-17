import pickle
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_PATH = os.path.join(BASE_DIR, "outputs", "history_lr_0.0005_dropout_0.2.pkl"
)

with open(HISTORY_PATH, "rb") as f:
    history = pickle.load(f)

print(history.keys())
print("Final training accuracy:", history["accuracy"][-1])
print("Final validation accuracy:", history["val_accuracy"][-1])

print("Training loss:", history['loss'][-1])
print("Validation loss:", history['val_loss'][-1])