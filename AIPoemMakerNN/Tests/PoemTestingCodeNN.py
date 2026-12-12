import PoemTrainingCodeNN as trainer
import numpy as np
import json
import time
import sys

#Some customisable variables
temperature=1  #Hihger values give more variance

def load_weights(address_W: str, address_E: str, address_bias: str, address_dictionary:str) -> tuple:
  with open(address_W, "r", encoding="utf_8") as fw:
    W = np.array(json.load(fw))
  with open(address_E, "r", encoding="utf-8") as fe:
    E = np.array(json.load(fe))
  with open(address_bias, "r", encoding="utf_8") as fb:
    bias = np.array(json.load(fb))
  with open(address_dictionary, "r", encoding="utf-8") as fd:
    dictionary = np.array(json.load(fd))
  return (W, E, bias, dictionary)

def generate_poem(start: str, word_count: int, W: "np.ndarray", E: "np.ndarray", bias: "np.ndarray", dictionary: "np.ndarray", temperature: float, decay: float) -> str:
  start = start.lower()  #Convert to lowercase
  h_t = np.zeros(E.shape[1])  #Initialises memory to 0s, with same number of dimensions as E
  start = start.split()  #Convert to list
  for word in start:
    #Get memory for starting phrase, if given
    if not np.any(dictionary==word):  #If word isn't in dictionary
      word = ""  #Ignore word
    h_t = trainer.update_memory(word, decay, h_t, dictionary, E)
  generated_words = []
  current_word = start[-1]
  for i in range(word_count):
    if h_t[0]==[None]:
      probabilities = np.array([1/len(dictionary) for i in range(len(dictionary))])
    raw_scores = trainer.find_raw_score(W, h_t, bias)
    probabilities = trainer.convert_to_probability(raw_scores)
    probabilities **= 1/temperature  #Apply temperature
    probabilities = probabilities/np.sum(probabilities)
    next_word = np.random.choice(dictionary, p=probabilities)  #Chooses word based on probabilities
    h_t = trainer.update_memory(next_word, decay, h_t, dictionary, E)  #Update memory
    next_word = next_word.replace("<newline>", "\n")  #Convert token to newline
    next_word = next_word.replace("<comma>", ",")  #Convert token to newline
    next_word = next_word.replace("<period>", ".")  #Convert token to newline
    next_word = next_word.replace("<semicolon>", ";")  #Convert token to newline
    generated_words.append(next_word)
    current_word = next_word
  poem = start+generated_words  #Complete poem
  return poem

if __name__=="__main__":
  address_W = trainer.model_address_W
  address_E = trainer.model_address_E
  address_bias = trainer.model_address_bias
  address_dictionary = trainer.address_dictionary
  decay = trainer.decay
  W, E, bias, dictionary = load_weights(address_W, address_E, address_bias, address_dictionary)
  try:
    start = input("Enter the starting word/phrase: ")
    word_count = int(input("How many words to generate? "))
    poem = generate_poem(start, word_count, W, E, bias, dictionary, temperature, decay)
    poem = " ".join(poem)
  except:
    print("An error occured!")
    time.sleep(2)
    sys.exit()
  else:
    print("\n")
    print(poem)
    time.sleep(10)


