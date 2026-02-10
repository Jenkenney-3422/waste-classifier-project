import matplotlib.pyplot as plt

# You can manually grab these numbers from your terminal output
epochs = range(1, 16)
train_acc = [0.35, 0.42, 0.46, 0.48, 0.50, 0.51, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.59, 0.60]
val_acc = [0.42, 0.47, 0.47, 0.50, 0.50, 0.52, 0.54, 0.53, 0.55, 0.56, 0.55, 0.58, 0.56, 0.58, 0.58]

plt.figure(figsize=(10, 5))
plt.plot(epochs, train_acc, label='Training Accuracy', color='blue')
plt.plot(epochs, val_acc, label='Validation Accuracy', color='orange')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Save the plot instead of showing it
plt.savefig('accuracy_chart.png')
print("✅ Chart saved as accuracy_chart.png")
