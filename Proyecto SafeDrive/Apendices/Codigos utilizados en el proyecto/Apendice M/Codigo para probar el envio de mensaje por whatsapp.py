from twilio.rest import Client

# Tus credenciales
account_sid = ''
auth_token = ''
client = Client(account_sid, auth_token)

message = client.messages.create(
    from_='whatsapp:+14155238886',  # Nï¿½mero de Twilio para WhatsApp
    body='https://shelia-retaliative-addedly.ngrok-free.dev',
    to='whatsapp:+5215530734620'  # Tu nï¿½mero
)

print(f"Mensaje SID: {message.sid}")
