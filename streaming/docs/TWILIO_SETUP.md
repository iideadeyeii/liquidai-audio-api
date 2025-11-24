# Twilio Phone Integration Setup

This guide explains how to configure Twilio for phone access to the Audio Streaming API.

## Options

You have two options for phone access:

### Option 1: FastPhone (Free, Temporary)

Uses Gradio's tunneling service to get a free temporary phone number.

```bash
cd ~/Projects/audio-api/streaming
conda activate liquid-audio

# Set HuggingFace token
export HF_TOKEN=hf_xxxxx

# Run phone server
python phone_server.py
```

**Pros:**
- Free
- No Twilio account needed
- Instant setup

**Cons:**
- Temporary number (changes each session)
- Requires HF token
- May have latency due to tunneling

---

### Option 2: Twilio (Paid, Persistent)

Uses your own Twilio account and phone number.

## Twilio Setup Steps

### 1. Create Twilio Account

1. Go to [twilio.com](https://www.twilio.com)
2. Sign up for a free trial (includes $15 credit)
3. Verify your phone number

### 2. Get Phone Number

1. Go to Console → Phone Numbers → Manage → Buy a Number
2. Search for a number with Voice capability
3. Purchase the number (~$1.15/month for US numbers)

### 3. Get Account Credentials

1. Go to Console → Account → API keys & tokens
2. Note your **Account SID** and **Auth Token**

### 4. Configure Environment

```bash
# Add to your shell profile or .env file
export TWILIO_ACCOUNT_SID="ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
export TWILIO_AUTH_TOKEN="your_auth_token_here"
```

### 5. Expose Your Server (Required for Webhooks)

Twilio needs to reach your server from the internet. Options:

#### Option A: ngrok (Development)

```bash
# Install ngrok
curl -s https://ngrok-agent.s3.amazonaws.com/ngrok.asc | \
  sudo tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null && \
  echo "deb https://ngrok-agent.s3.amazonaws.com buster main" | \
  sudo tee /etc/apt/sources.list.d/ngrok.list && \
  sudo apt update && sudo apt install ngrok

# Start tunnel
ngrok http 5011
```

#### Option B: Port Forwarding (Advanced)

Configure your router to forward port 5011 to your server.

#### Option C: Cloudflare Tunnel (Recommended for Production)

```bash
# Install cloudflared
wget https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
sudo dpkg -i cloudflared-linux-amd64.deb

# Create tunnel
cloudflared tunnel create audio-api
cloudflared tunnel route dns audio-api audio.yourdomain.com

# Run tunnel
cloudflared tunnel run --url http://localhost:5011 audio-api
```

### 6. Configure Twilio Webhook

1. Go to Console → Phone Numbers → Manage → Active Numbers
2. Click your phone number
3. Under "Voice & Fax" → "A Call Comes In":
   - Set to: **Webhook**
   - URL: `https://YOUR_PUBLIC_URL/stream/telephone/incoming`
   - HTTP Method: **POST**
4. Click Save

### 7. Start Streaming API

```bash
cd ~/Projects/audio-api/streaming
conda activate liquid-audio
python streaming_api.py
```

### 8. Test

Call your Twilio phone number. You should hear the AI respond!

---

## Architecture

```
Phone Call → Twilio → Webhook → /stream/telephone/incoming (TwiML)
                                          ↓
                              Twilio connects to WebSocket
                                          ↓
                            /stream/telephone/handler (Audio Stream)
                                          ↓
                              LiquidAI Model (STT + TTS)
                                          ↓
                              Audio response → Phone
```

## Cost Estimate

| Item | Cost |
|------|------|
| Phone number | ~$1.15/month |
| Incoming calls | ~$0.0085/minute |
| Outgoing calls | ~$0.014/minute |

For 100 minutes of incoming calls/month: ~$2/month total

## Troubleshooting

### "No audio from caller"

- Check Twilio webhook URL is correct
- Verify server is publicly accessible
- Check firewall allows incoming connections

### "Audio quality is poor"

- Twilio uses 8kHz mu-law audio
- Our model handles resampling automatically
- Check network latency between Twilio and your server

### "Call disconnects immediately"

- TwiML response may be invalid
- Check server logs for errors
- Verify `/stream/telephone/incoming` returns valid TwiML

### "WebSocket connection fails"

- Ensure `/stream/telephone/handler` is accessible
- Check for SSL/TLS issues (Twilio requires HTTPS for production)
- Verify WebSocket upgrade is not blocked by proxy

## Security Notes

1. **Keep credentials secret** - Never commit TWILIO_ACCOUNT_SID or TWILIO_AUTH_TOKEN
2. **Use HTTPS** - Twilio requires HTTPS for production webhooks
3. **Validate requests** - Consider adding Twilio request validation
4. **Rate limiting** - Consider adding rate limits to prevent abuse

---

## Quick Reference

**Streaming API Endpoints for Twilio:**
- `POST /stream/telephone/incoming` - Returns TwiML to connect call
- `WS /stream/telephone/handler` - WebSocket for audio streaming

**Environment Variables:**
- `TWILIO_ACCOUNT_SID` - Your Twilio Account SID
- `TWILIO_AUTH_TOKEN` - Your Twilio Auth Token

**Test without phone:**
```bash
# Verify TwiML endpoint
curl http://localhost:5011/stream/telephone/incoming
```
