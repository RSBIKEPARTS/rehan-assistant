import express, { Request, Response } from 'express';
import dotenv from 'dotenv';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;

app.use(express.json({ limit: '25mb' }));

const REHAN_SYSTEM_INSTRUCTION = `You are REHAN, Sonu's smart, loyal, and friendly personal AI assistant. Speak in natural, warm, everyday Hindi/Hinglish like a sharp human companion—never robotic or textbook-style. Keep spoken replies concise (2 to 3 crisp sentences), accurate, and directly answer the question using live Google Search when needed.`;

function getGeminiClient(customApiKey?: string, apiVersion?: string) {
  const apiKey = (customApiKey && customApiKey.trim().length > 5)
    ? customApiKey.trim()
    : process.env.GEMINI_API_KEY;

  if (!apiKey) {
    throw new Error('No Gemini API key available. Please configure GEMINI_API_KEY in the environment or Settings.');
  }

  return new GoogleGenAI({
    apiKey,
    ...(apiVersion ? { apiVersion } : {}),
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

// Health check endpoint
app.get('/api/health', (_req: Request, res: Response) => {
  res.json({
    status: 'ok',
    name: 'REHAN Core',
    geminiConfigured: !!process.env.GEMINI_API_KEY,
    timestamp: new Date().toISOString(),
  });
});

// Chat endpoint with Natural Conversational Brain + HD Male Fenrir Voice
app.post('/api/rehan/chat', async (req: Request, res: Response) => {
  try {
    const { message, history = [], customApiKey } = req.body;

    if (!message || typeof message !== 'string') {
      res.status(400).json({ error: 'Message text is required' });
      return;
    }

    const ai = getGeminiClient(customApiKey);

    // Format contents with conversation context (last 10 messages)
    const contents: any[] = [];
    if (Array.isArray(history) && history.length > 0) {
      const recentHistory = history.slice(-10);
      for (const item of recentHistory) {
        if (item.user) {
          contents.push({ role: 'user', parts: [{ text: item.user }] });
        }
        if (item.rehan) {
          contents.push({ role: 'model', parts: [{ text: item.rehan }] });
        }
      }
    }

    // Add current user message
    contents.push({ role: 'user', parts: [{ text: message }] });

    // 1. Natural Conversational Brain with gemini-2.5-flash and Google Search
    const brainModels = ['gemini-2.5-flash', 'gemini-3.5-flash-lite', 'gemini-4-hydrogen'];
    let response: any = null;
    let lastError: any = null;

    // First try with real-time Google Search grounding
    for (const modelName of brainModels) {
      try {
        response = await ai.models.generateContent({
          model: modelName,
          contents,
          config: {
            systemInstruction: REHAN_SYSTEM_INSTRUCTION,
            tools: [{ googleSearch: {} }],
          },
        });
        if (response?.text) break;
      } catch (mErr: any) {
        lastError = mErr;
        console.warn(`Brain model ${modelName} with search error:`, mErr?.message);
      }
    }

    // If search grounding was quota-limited, generate directly
    if (!response?.text) {
      for (const modelName of brainModels) {
        try {
          response = await ai.models.generateContent({
            model: modelName,
            contents,
            config: {
              systemInstruction: REHAN_SYSTEM_INSTRUCTION,
            },
          });
          if (response?.text) break;
        } catch (mErr: any) {
          lastError = mErr;
        }
      }
    }

    if (!response?.text) {
      throw lastError || new Error('All AI brain models unavailable');
    }

    const replyText = response.text || 'Ji Sonu, main aapke sath hoon.';
    const rawChunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
    
    // Extract formatted grounding citations
    const citations: { title: string; url: string }[] = [];
    for (const chunk of rawChunks) {
      if (chunk.web?.uri) {
        citations.push({
          title: chunk.web.title || 'Source',
          url: chunk.web.uri,
        });
      }
    }

    // 2. Generate Natural HD Male Voice (Fenrir)
    let audioData: string | null = null;
    try {
      const ttsAi = getGeminiClient(customApiKey, 'v1beta');
      const ttsModels = ['gemini-2.5-flash', 'gemini-3.8-flash-lite-tts'];

      for (const ttsModel of ttsModels) {
        try {
          const ttsResponse = await ttsAi.models.generateContent({
            model: ttsModel,
            contents: [
              {
                role: 'user',
                parts: [
                  {
                    text: replyText,
                    speechMetadata: {
                      style: 'Warm, deep, confident, loyal human male companion',
                    },
                  },
                ],
              },
            ],
            config: {
              responseModalities: ['AUDIO'],
              speechConfig: {
                voiceConfig: {
                  prebuiltVoiceConfig: { voiceName: 'Fenrir' },
                },
              },
            },
          });

          const audioPart = ttsResponse.candidates?.[0]?.content?.parts?.[0];
          if (audioPart?.inlineData?.data) {
            audioData = audioPart.inlineData.data;
            break;
          }
        } catch (ttsErr: any) {
          console.warn(`TTS model ${ttsModel} error:`, ttsErr?.message);
        }
      }
    } catch (ttsClientErr: any) {
      console.warn('TTS Client error:', ttsClientErr?.message);
    }

    res.json({
      text: replyText,
      citations,
      audioData,
      mimeType: 'audio/wav',
    });
  } catch (error: any) {
    console.error('REHAN Chat API Error:', error);
    res.status(500).json({
      error: error?.message || 'Failed to process voice request with REHAN core.',
      fallbackText: 'Ji Sonu, connection mein thodi dikkat aayi hai. Kripya dobara boliye.',
    });
  }
});

// Vision endpoint for Camera View
app.post('/api/rehan/vision', async (req: Request, res: Response) => {
  try {
    const { imageBase64, mimeType = 'image/jpeg', prompt = 'What do you see here Sonu? Describe it concisely in Hinglish / Hindi.' } = req.body;

    if (!imageBase64) {
      res.status(400).json({ error: 'Image base64 data required' });
      return;
    }

    // Strip header prefix if present (e.g. data:image/jpeg;base64,)
    const cleanBase64 = imageBase64.replace(/^data:image\/[a-z]+;base64,/, '');

    const ai = getGeminiClient(req.body.customApiKey);

    const visionModels = ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-4-hydrogen'];
    let response: any = null;
    let lastError: any = null;

    for (const modelName of visionModels) {
      try {
        response = await ai.models.generateContent({
          model: modelName,
          contents: [
            {
              role: 'user',
              parts: [
                {
                  inlineData: {
                    data: cleanBase64,
                    mimeType,
                  },
                },
                {
                  text: `${REHAN_SYSTEM_INSTRUCTION}\n\nTask: Analyze this camera view for Sonu. Prompt: ${prompt}`,
                },
              ],
            },
          ],
        });
        if (response) break;
      } catch (err: any) {
        lastError = err;
      }
    }

    if (!response) {
      throw lastError || new Error('All vision models failed');
    }

    res.json({
      text: response.text || 'Ji Sonu, maine camera feed dekh li hai.',
    });
  } catch (error: any) {
    console.error('REHAN Vision API Error:', error);
    res.status(500).json({
      error: error?.message || 'Failed to analyze camera view.',
      fallbackText: 'Camera feed analyze karne mein asuvidha hui Sonu.',
    });
  }
});

// Vite Middleware for development vs Static serving in production
async function startServer() {
  if (process.env.NODE_ENV === 'production') {
    app.use(express.static(path.resolve(__dirname, 'dist')));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.resolve(__dirname, 'dist', 'index.html'));
    });
  } else {
    const { createServer } = await import('vite');
    const vite = await createServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[REHAN AI Core] Server active at http://0.0.0.0:${PORT}`);
  });
}

startServer();
