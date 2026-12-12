import json
dictionary=[]
with open("D:/PythonPrograms/AI_Code/dictionary.txt", encoding="UTF-8") as d:
    for line in d:
        dictionary.append(line.strip())
with open("D:/PythonPrograms/AI_Code/Dictionary.json", "w", encoding="UTF-8") as di:
    json.dump(dictionary, di, indent=2)

