from collections import defaultdict,Counter  #For simpler+faster dictionary code
import pickle #For saving+accessing model dictionary from a file

try:
    with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained6.pkl","rb") as training6:
        tdict6=pickle.load(training6)
    with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained5.pkl","rb") as training5:
        tdict5=pickle.load(training5)
    with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained4.pkl","rb") as training4:
        tdict4=pickle.load(training4)
    with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained3.pkl","rb") as training3:
        tdict3=pickle.load(training3)
    with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained2.pkl","rb") as training2:
        tdict2=pickle.load(training2)
    with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained1.pkl","rb") as training1:
        tdict1=pickle.load(training1)
    with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained0.pkl","rb") as training0:
        tdict0=pickle.load(training0)
        #If file already exists, then tdictn accesses last trained model
except:
    tdict6=defaultdict(Counter)
    tdict5=defaultdict(Counter)
    tdict4=defaultdict(Counter)     #If the key isn't there, value initialized to word:count
    tdict3=defaultdict(Counter)
    tdict2=defaultdict(Counter)
    tdict1=defaultdict(Counter)
    tdict0=defaultdict(Counter)
    #If file doesn't exist, then tdict is declared as defaultdict
with open("D:/PoemMaker/AIPoemMaker/TrainingData.txt",encoding="UTF-8") as tdata:  #Opens in r mode by default
    for line in tdata:    #Reads file line-by-line
        line=line.lower()     #Improves model learning- Hello is the same as hello
        words=line.split()    #Uses spaces, tabs and newlines as delimiter for splitting
        n=len(words)
        table=str.maketrans("","","!\"#$%&'()*+,-./:;<=>?@[\]^_`{|}~")  #Makes a translation table that can remove certain symbols
        linef=line.translate(table)   #Actually removes the symbols from the table
        linef=linef.strip()  #Removes leading and trailing \n,\t and spaces
        if not linef:
            continue
        for g in range(n-6):
            prevwords=(words[g],words[g+1],words[g+2],words[g+3],words[g+4],words[g+5])
            nextword=words[g+6]
            tdict6[prevwords][nextword]+=1
        for h in range(n-5):
            prevwords=(words[h],words[h+1],words[h+2],words[h+3],words[h+4])
            nextword=words[h+5]
            tdict5[prevwords][nextword]+=1
        for i in range(n-4):
            prevwords=(words[i],words[i+1],words[i+2],words[i+3])
            nextword=words[i+4]
            tdict4[prevwords][nextword]+=1
            #Update the dictionary containing 4 previous words
        for j in range(n-3):
            prevwords=(words[j],words[j+1],words[j+2])
            nextword=words[j+3]
            tdict3[prevwords][nextword]+=1
            #Update the dictionary containing 3 previous words
        for k in range(n-2):
            prevwords=(words[k],words[k+1])
            nextword=words[k+2]
            tdict2[prevwords][nextword]+=1
            #Update the dictionary containing 2 previous words
        for l in range(n-1):
            prevwords=(words[l],)  #Trailing comma to create tuple instead of string
            nextword=words[l+1]
            tdict1[prevwords][nextword]+=1
            #Update the dictionary containing 1 previous word
        if words:  #To check if words actually has any items
            tdict0[()][words[0]]+=1
        #Update the dictionary for sentence/line beginnings
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained6.pkl","wb") as trained6:
    pickle.dump(tdict6,trained6)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained5.pkl","wb") as trained5:
    pickle.dump(tdict5,trained5)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained4.pkl","wb") as trained4:
    pickle.dump(tdict4,trained4)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained3.pkl","wb") as trained3:
    pickle.dump(tdict3,trained3)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained2.pkl","wb") as trained2:
    pickle.dump(tdict2,trained2)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained1.pkl","wb") as trained1:
    pickle.dump(tdict1,trained1)
with open("D:/PythonPrograms/PoemMaker/AIPoemMaker/Trained0.pkl","wb") as trained0:
    pickle.dump(tdict0,trained0)
print(tdict6,"\n",tdict5,"\n",tdict4,"\n",tdict3,"\n",tdict2,"\n",tdict1,"\n",tdict0,"\n")
