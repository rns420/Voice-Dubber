import { Router } from "express";

const router = Router();

// Curated list of Edge-TTS English voices (from pyvideotrans edge_tts.json)
const ENGLISH_VOICES = [
  { id: "en-US-GuyNeural", name: "Guy", gender: "Male", locale: "en-US", description: "American English, Male — Deep and authoritative" },
  { id: "en-US-AriaNeural", name: "Aria", gender: "Female", locale: "en-US", description: "American English, Female — Clear and expressive" },
  { id: "en-US-JennyNeural", name: "Jenny", gender: "Female", locale: "en-US", description: "American English, Female — Warm and conversational" },
  { id: "en-US-DavisNeural", name: "Davis", gender: "Male", locale: "en-US", description: "American English, Male — Confident and casual" },
  { id: "en-US-AmberNeural", name: "Amber", gender: "Female", locale: "en-US", description: "American English, Female — Friendly and bright" },
  { id: "en-US-AnaNeural", name: "Ana", gender: "Female", locale: "en-US", description: "American English, Female — Cheerful and youthful" },
  { id: "en-US-BrandonNeural", name: "Brandon", gender: "Male", locale: "en-US", description: "American English, Male — Upbeat and energetic" },
  { id: "en-US-ChristopherNeural", name: "Christopher", gender: "Male", locale: "en-US", description: "American English, Male — Smooth and professional" },
  { id: "en-US-CoraNeural", name: "Cora", gender: "Female", locale: "en-US", description: "American English, Female — Composed and eloquent" },
  { id: "en-US-ElizabethNeural", name: "Elizabeth", gender: "Female", locale: "en-US", description: "American English, Female — Mature and articulate" },
  { id: "en-US-EricNeural", name: "Eric", gender: "Male", locale: "en-US", description: "American English, Male — Relaxed and measured" },
  { id: "en-US-JacobNeural", name: "Jacob", gender: "Male", locale: "en-US", description: "American English, Male — Crisp and clear" },
  { id: "en-US-MichelleNeural", name: "Michelle", gender: "Female", locale: "en-US", description: "American English, Female — Pleasant and approachable" },
  { id: "en-US-MonicaNeural", name: "Monica", gender: "Female", locale: "en-US", description: "American English, Female — Strong and direct" },
  { id: "en-US-RogerNeural", name: "Roger", gender: "Male", locale: "en-US", description: "American English, Male — Warm and trustworthy" },
  { id: "en-US-SteffanNeural", name: "Steffan", gender: "Male", locale: "en-US", description: "American English, Male — Engaging and versatile" },
  { id: "en-US-TonyNeural", name: "Tony", gender: "Male", locale: "en-US", description: "American English, Male — Assertive and direct" },
  { id: "en-US-NancyNeural", name: "Nancy", gender: "Female", locale: "en-US", description: "American English, Female — Sophisticated and refined" },
  { id: "en-GB-RyanNeural", name: "Ryan", gender: "Male", locale: "en-GB", description: "British English, Male — Distinguished and polished" },
  { id: "en-GB-SoniaNeural", name: "Sonia", gender: "Female", locale: "en-GB", description: "British English, Female — Precise and articulate" },
  { id: "en-GB-LibbyNeural", name: "Libby", gender: "Female", locale: "en-GB", description: "British English, Female — Natural and warm" },
  { id: "en-GB-AbbiNeural", name: "Abbi", gender: "Female", locale: "en-GB", description: "British English, Female — Fresh and contemporary" },
  { id: "en-GB-AlfieNeural", name: "Alfie", gender: "Male", locale: "en-GB", description: "British English, Male — Casual and conversational" },
  { id: "en-AU-WilliamNeural", name: "William", gender: "Male", locale: "en-AU", description: "Australian English, Male — Confident and warm" },
  { id: "en-AU-NatashaNeural", name: "Natasha", gender: "Female", locale: "en-AU", description: "Australian English, Female — Natural and friendly" },
  { id: "en-IN-NeerjaNeural", name: "Neerja", gender: "Female", locale: "en-IN", description: "Indian English, Female — Expressive and clear" },
  { id: "en-IN-PrabhatNeural", name: "Prabhat", gender: "Male", locale: "en-IN", description: "Indian English, Male — Articulate and warm" },
  { id: "en-CA-ClaraNeural", name: "Clara", gender: "Female", locale: "en-CA", description: "Canadian English, Female — Gentle and clear" },
  { id: "en-CA-LiamNeural", name: "Liam", gender: "Male", locale: "en-CA", description: "Canadian English, Male — Relaxed and approachable" },
  { id: "en-IE-EmilyNeural", name: "Emily", gender: "Female", locale: "en-IE", description: "Irish English, Female — Bright and melodic" },
];

// GET /api/voices
router.get("/", (_req, res) => {
  res.json(ENGLISH_VOICES);
});

export { router as voicesRouter };
export { ENGLISH_VOICES };
