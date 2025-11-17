from flask import flask

app=flask(__name__)

@app.route('/')
def hello_word():
    return "hello word"
if __name__==("__name__"):
    app.run=("debug=true")

# random chatbot using gemini


# student name, courses, instructer, relatioship between these 3 then we will ask questin which intructetr teach ehikch course etc 
#use neo4g