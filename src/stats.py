import numpy as np
import matplotlib.pyplot as plt

# Load training history
history = np.load('training_history.npy', allow_pickle=True).item()

def plot_model_history(history):
    fig, axs = plt.subplots(1,2,figsize=(15,5))
    
    # Accuracy
    axs[0].plot(history['accuracy'])
    axs[0].plot(history['val_accuracy'])
    axs[0].set_title('Model Accuracy')
    axs[0].set_ylabel('Accuracy')
    axs[0].set_xlabel('Epoch')
    axs[0].legend(['train','val'], loc='best')
    
    # Loss
    axs[1].plot(history['loss'])
    axs[1].plot(history['val_loss'])
    axs[1].set_title('Model Loss')
    axs[1].set_ylabel('Loss')
    axs[1].set_xlabel('Epoch')
    axs[1].legend(['train','val'], loc='best')
    
    plt.tight_layout()
    plt.savefig('training_plot.png')
    plt.show()

plot_model_history(history)
