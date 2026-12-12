import pickle
import json
import random
import string
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained6.pkl","rb") as t6:
    tdict6=pickle.load(t6)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained5.pkl","rb") as t5:
    tdict5=pickle.load(t5)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained4.pkl","rb") as t4:
    tdict4=pickle.load(t4)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained3.pkl","rb") as t3:
    tdict3=pickle.load(t3)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained2.pkl","rb") as t2:
    tdict2=pickle.load(t2)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained1.pkl","rb") as t1:
    tdict1=pickle.load(t1)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained0.pkl","rb") as t0:
    tdict0=pickle.load(t0)
#Getting the trained models
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Dictionary.json") as dictionary:
    dictionary=json.load(dictionary)

def chooseword(d, feel=1):
    words=list(d.keys())
    chance=list(d.values())
    chance=[a**(1/feel) for a in chance]
    return random.choices(words,weights=chance)[0]
    #This will choose a random number from the keys(words) based on the number of times it appeared in training(chance)

def generateword(num, sent=None, feel=1):
    bannedwords=["footnote"]
    nextword=None
    bfeel=feel
    if sent:
        sentence=sent.lower().split()  #Converts to lowercase and splits using " " as delimiter(space)
    else:
        currentword=chooseword(tdict0[()], feel)  #Chooses a random word from tdict0
        sentence=[currentword]
    for i in range(num):
        repetitions=0
        while True:
            nextword=None
            
            if repetitions>=10:
                bfeel=feel     #Backup for user's feel input
                feel+=0.1    #Increase chance of other words
                nextword=chooseword(tdict0[()], feel)
                while (nextword==prevwords[-1] or (nextword in dictionary)):
                    nextword=chooseword(tdict0[()], feel)    #Choose with no context for non-repeating words
                    
            if repetitions==0:
                feel=bfeel
                
            if len(sentence)>=6 and nextword is None:
                prevwords=sentence[-6:]
                if tuple(prevwords) in tdict6:
                    nextword=chooseword(tdict6[tuple(prevwords)], feel)
                if nextword==prevwords[-1]:
                    nextword=None    #Prevent large repeats
                    repetitions+=1
                    
            if len(sentence)>=5 and nextword is None:
                prevwords=sentence[-5:]
                if tuple(prevwords) in tdict5:
                    nextword=chooseword(tdict5[tuple(prevwords)], feel)
                if nextword==prevwords[-1]:
                    nextword=None
                    repetitions+=1
                    
            if len(sentence)>=4 and nextword is None:
                prevwords=sentence[-4:]
                if tuple(prevwords) in tdict4:
                    nextword=chooseword(tdict4[tuple(prevwords)], feel)
                if nextword==prevwords[-1]:
                    nextword=None 
                    repetitions+=1
                    
            if len(sentence)>=3 and nextword is None:
                prevwords=sentence[-3:]
                if tuple(prevwords) in tdict3:
                    nextword=chooseword(tdict3[tuple(prevwords)], feel)
                if nextword==prevwords[-1]:
                    nextword=None
                    repetitions+=1
                    
            if len(sentence)>=2 and nextword is None:
                prevwords=sentence[-2:]
                if tuple(prevwords) in tdict2:
                    nextword=chooseword(tdict2[tuple(prevwords)], feel)
                if nextword==prevwords[-1]:
                    nextword=None
                    repetitions+=1
                    
            if len(sentence)>=1 and nextword is None:
                prevwords=(sentence[-1],)
                if tuple(prevwords) in tdict1:
                    nextword=chooseword(tdict1[tuple(prevwords)], feel)
                if nextword==prevwords[-1]:
                    nextword=None
                    repetitions+=1
            if nextword is None:
                nextword=chooseword(tdict0[()], feel)

            table=str.maketrans("", "", string.punctuation)  #This creates a mapping object that can remove !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~ using string.punctuation()
            nextwordf=nextword.translate(table)  #Uses table to remove extra punctuation
            nextwordf=nextwordf.replace("—","")  #Replaces —(em-dash) as it is not included in string.punctuation
            nextwordf=nextwordf.strip() #Removes trailing and beginning \n and spaces
            
            if "~" in nextword:
                nextword=nextword.replace("~","")  #Remove any extra ~ symbols
                nextword+="\n"  #Add newline

            if not nextwordf:   #Checks if nextwordf is now empty(it was just a newline/character)
                repetitions+=1
                continue
            
            #print(repr(nextword), repetitions)  #For debugging
            
            try:
                assert nextwordf not in bannedwords
                assert nextwordf in dictionary
                repetitions=0
                break
            except (AssertionError):
                repetitions+=1
                continue
        table=str.maketrans("", "", "\"$%&()*+/<=>@[\]^_`{|}~")
        nextword=nextword.translate(table)  #Removes unnecesary symbols
        sentence.append(nextword)
        
    #Formatting for last word of the poem
    lastword=sentence[-1]
    lastword=lastword.rstrip(string.punctuation+" "+"\n")     #Removes pre-existing punctuation, spaces and newlines
    lastword+="."  #Adds a period at the end
    sentence[-1]=lastword
    
    return " ".join(sentence)   #To convert list sentence into a string with separator " " (space)
number=int(input("How many words to generate? "))
text=input("Enter starting word/phrase/sentence: ")
feel=float(input("Enter the feel (from 0.5-1.5), where a higher number leads to more varied responses and vice versa:"))
print("\n")
print(generateword(number, text, feel))
