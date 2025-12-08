from flask import Flask, request
app = Flask(__name__)

@app.route('/comando', methods=['GET'])
def enviar_comando():
    return "ENVIAR_COORDENADAS"

@app.route('/coordenadas', methods=['POST'])
def recibir_coordenadas():
    data = request.json
    print("Coordenadas recibidas:", data)
    return "OK"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
