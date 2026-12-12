import numpy as np
import re
import json
import sys
import time

#Some customisable variables
dimensions = 10  #Number of values stored for each word
learning_rate = 0.001  #Change value for weights
learning_rate_decay = 0.5  #How much the learning rate decreases when loss plateus, lower value means bigger reduction in learning rate
epochs = 2000  #Number of times it goes through training data
precision = 4  #Number of decimal places for weights
weights_range = (-0.1, 0.1)  #Range of inital weights
decay = 0.9  #Memory of previous words from 0-1, higher number means better memory and lower decay
training_data_address = "D:/PythonPrograms/PoemMaker/AIPoemMakerNN/TrainingData.txt"  #Address of training data
model_address_W = "D:/PythonPrograms/PoemMaker/AIPoemMakerNN/TrainedW.json"  #Address to save W weights
model_address_E = "D:/PythonPrograms/PoemMaker/AIPoemMakerNN/TrainedE.json"  #Address to save E embeddings
model_address_bias = "D:/PythonPrograms/PoemMaker/AIPoemMakerNN/TrainedBias.json"  #Address to save bias
address_dictionary = "D:/PythonPrograms/PoemMaker/AIPoemMakerNN/TrainedDictionary.json"  #Address to save model's dictionary

minimum = weights_range[0]
maximum = weights_range[1]

def get_training_data(address: "str") -> tuple:
  with open(address, 'r', encoding="utf-8") as tdata:
    dictionary = set()
    poems = []
    for line in tdata:
      line = line.replace("\n", " <newline> ")  #Make newline its own word
      line = line.replace(",", " <comma> ")
      line = line.replace(".", " <period> ")
      line = line.replace(";", " <semicolon> ")
      for word in line.split():
        word = word.lower() #Convert to lowercase
        word = re.sub("[^a-zA-Z<>]", "", word)  #Remove all non-alphabet or token characters
        dictionary.add(word)
        poems.append(word)
  dictionary = np.array(list(dictionary), dtype=str)  #Convert to a numpy array to preserve order
  dictionary.sort()  #Sort alphabetically
  return (poems, dictionary)

def initialize_weights(dictionary: list[str], dimensions: int) -> tuple:
  #Initialize weights matrix W(words commonly used together)
  W = np.random.default_rng().uniform(minimum, maximum, size=(len(dictionary), dimensions)) #Weights matrix-words used together
  W = np.round(W, decimals=precision)  #Round off
  #Initialize weights/embedding matrix E(words with similar meaning)
  E = np.random.default_rng().uniform(minimum, maximum, size=(len(dictionary), dimensions)) #Embeddings matrix-semantic similarity
  E = np.round(E, decimals=precision)  #Round off
  return (W, E)

def get_word_values(word: str, dictionary: "np.ndarray", matrix: "np.ndarray") -> "np.ndarray":
  #Get a word's values from a matrix
  try:
    idx = np.where(dictionary==word)[0][0]  #Finds first occurence of word in matrix
  except IndexError:
    return [None]
  x_t = matrix[idx]  #Get values of word
  #print(x_t)
  return x_t

def update_memory(current_word: str, decay: float, prev_memory: "np.ndarray", dictionary: "np.ndarray", E: "np.ndarray") -> "np.ndarray":
  x_t = get_word_values(current_word, dictionary, E)
  if x_t[0]==None:  #If word not in dictionary
    return [None]
  prev_h_t = prev_memory*decay  #Multiplies each element of array with decay
  h_t = prev_h_t + x_t  #Adds elements of both arrays
  return h_t

def find_raw_score(matrix: "np.ndarray", h_t: "np.ndarray", bias: float) -> "np.ndarray":
  z_t = np.dot(matrix, h_t)+bias  #Calculate raw logit scores of all words, given specific context
  return z_t

def convert_to_probability(raw_scores: "np.ndarray") -> "np.ndarray":
  raw_scores = raw_scores-np.max(raw_scores)  #Prevents overflow in case of huge exponents by reducing them
  numerators = np.exp(raw_scores)  #Calculate numerators and store in array numerators
  denominator = np.sum(numerators) #Calculate denominator
  probabilities=numerators/denominator  #Find probabilities for each numerator
  return probabilities

def find_loss(probabilities: "np.ndarray", word: str, dictionary: "np.ndarray") -> "np.ndarray":
  idx = np.where(dictionary==word)[0][0]  #Find index of word
  loss = -np.log(probabilities[idx])  #Calculate by how much prediction was off for the word
  return loss

def update_weights(weights_matrix: "np.ndarray", learning_rate: float, probabilities: "np.ndarray", next_word: str, h_t: "np.ndarray", dictionary: "np.ndarray") -> "np.ndarray":
  idx = np.where(dictionary==next_word)[0][0]  #Get true target(next word)'s index in dictionary
  y_t = np.zeros(len(dictionary))  #y_t = true target or next word's one-hot array
  y_t[idx] = 1.0  #Make one-hot array with one at the correct dictionary index
  W = weights_matrix-(learning_rate*np.outer(probabilities-y_t, h_t))  #Calculate new weights
  return W

def update_embeddings(E: "np.ndarray", W: "np.ndarray", learning_rate: float, probabilities: "np.ndarray", next_word: str, current_word: str, h_t: "np.ndarray", dictionary: "np.ndarray") -> "np.ndarray":
  next_idx = np.where(dictionary==next_word)[0][0]  #Get index of next word
  current_idx = np.where(dictionary==current_word)[0][0]  #Get index of current word
  y_t = np.zeros(len(dictionary))
  y_t[next_idx] = 1.0  #Make a one-hot array for the target word
  output_error = probabilities-y_t  #Calculate output error
  hidden_error = np.dot(W.T, output_error)  #Calculate hidden error=Transpose of W . Output Error
  E[current_idx] = E[current_idx]-(learning_rate*hidden_error)  #Update E
  return E

def update_bias(bias: "np.ndarray", learning_rate: float, probabilities: "np.ndarray", next_word: str, dictionary: "np.ndarray") -> "np.ndarray":
  next_idx = np.where(dictionary==next_word)[0][0]
  y_t = np.zeros(len(dictionary))
  y_t[next_idx] = 1.0  #Make one-hot array
  output_error = probabilities-y_t
  bias = bias-(learning_rate*output_error)
  return bias

def save_weights(W: "np.ndarray", E: "np.ndarray", bias: "np.ndarray", dictionary: "np.ndarray", address_W: str, address_E: str, address_b: str, address_dictionary: str) -> bool:
  W = W.tolist()
  E = E.tolist()
  bias = bias.tolist()
  dictionary = dictionary.tolist()
  try:
    with open(address_W, "w") as fw:
      json.dump(W, fw, indent=2)
    with open(address_E, "w") as fe:
      json.dump(E, fe, indent=2)
    with open(address_b, "w") as fb:
      json.dump(bias, fb, indent=2)
    with open(address_dictionary, "w") as fd:
      json.dump(dictionary, fd, indent=2)
  except:
    return 0
  else:
    return 1

if __name__=="__main__":
  print("Loading training data...")
  poems, dictionary=get_training_data(training_data_address)
  print("Initializing weights...")
  W, E=initialize_weights(dictionary, dimensions)
  bias=np.zeros(len(dictionary))  #Initialize bias
  print("Training...")
  try:
    old_loss = 100  #So that at epoch 1, old_loss>epoch_loss
    for e in range(epochs):  #Go through training data multiple times
      h_t = np.zeros(dimensions)  #Initialize hidden state as 0s
      epoch_loss = 0
      for i in range(len(poems)-1):
        next_word = poems[i+1]
        current_word = poems[i]
        h_t = update_memory(current_word, decay, h_t, dictionary, E)
        if h_t[0]==None:
          print("Error! Word not found in dictionary")
          sys.exit()
        raw_scores = find_raw_score(W, h_t, bias)
        probabilities = convert_to_probability(raw_scores)
        loss = find_loss(probabilities, next_word, dictionary)  #Find loss
        epoch_loss += loss  #Add to total epoch loss
        E = update_embeddings(E, W, learning_rate, probabilities, next_word, current_word, h_t, dictionary)
        W = update_weights(W, learning_rate, probabilities, next_word, h_t, dictionary)
        bias = update_bias(bias, learning_rate, probabilities, next_word, dictionary)
      print("Epoch", e+1, "completed. Average Loss =", epoch_loss/(len(poems)-1))  #Print epoch number and loss
      loss = epoch_loss/(len(poems)-1)
      if loss>old_loss:
          print(f"Reducing learning rate from {learning_rate} to {learning_rate*learning_rate_decay}")
          learning_rate = learning_rate*learning_rate_decay
      old_loss = epoch_loss/(len(poems)-1)  #Get old loss
  except KeyboardInterrupt:
    print("Saving model...")
    s = save_weights(W, E, bias, dictionary, model_address_W, model_address_E, model_address_bias, address_dictionary)
    if s==1:
      print("Weights saved successfully!")
    else:
      print("Weights couldn't be saved!")
    input()
    sys.exit()
  else:
    print("Saving model...")
    s = save_weights(W, E, bias, dictionary, model_address_W, model_address_E, model_address_bias, address_dictionary)
    if s==1:
      print("Weights saved successfully!")
    else:
      print("Weights couldn't be saved!")
    input()
    sys.exit()