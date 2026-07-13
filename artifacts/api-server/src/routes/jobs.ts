import { Router, Request, Response } from "express";
import multer from "multer";
import { v4 as uuidv4 } from "uuid";
import path from "path";
import fs from "fs";
import { spawn } from "child_process";
import { db } from "@workspace/db";
import { jobsTable } from "@workspace/db";
import { eq, desc } from "drizzle-orm";
import { logger } from "../lib/logger";
import {
  GetJobParams,
  DeleteJobParams,
  GetJobSpeakersParams,
  AssignSpeakerVoiceParams,
  AssignSpeakerVoiceBody,
  StartJobParams,
  StartJobBody,
} from "@workspace/api-zod";

const router = Router();

// Storage directories
const UPLOADS_DIR = path.join(process.cwd(), "uploads");
const JOBS_DIR = path.join(process.cwd(), "jobs");

// Ensure directories exist
[UPLOADS_DIR, JOBS_DIR].forEach((dir) => {
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
});

// Multer config: store video uploads
const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, UPLOADS_DIR),
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname);
    cb(null, `${uuidv4()}${ext}`);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: 2 * 1024 * 1024 * 1024 }, // 2 GB
  fileFilter: (_req, file, cb) => {
    const allowed = [".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"];
    const ext = path.extname(file.originalname).toLowerCase();
    if (allowed.includes(ext)) {
      cb(null, true);
    } else {
      cb(new Error(`Unsupported format: ${ext}. Allowed: ${allowed.join(", ")}`));
    }
  },
});

// Helper: format job row to API shape
function formatJob(row: typeof jobsTable.$inferSelect) {
  return {
    id: row.id,
    originalFilename: row.originalFilename,
    status: row.status as "pending" | "processing" | "completed" | "failed",
    stage: row.stage,
    progress: row.progress,
    message: row.message,
    resultUrl: row.status === "completed" ? `/api/jobs/${row.id}/result` : null,
    duration: row.duration ? parseFloat(row.duration) : null,
    createdAt: row.createdAt.toISOString(),
    updatedAt: row.updatedAt.toISOString(),
    numSpeakers: row.numSpeakers,
    voiceRole: row.voiceRole,
    whisperModel: row.whisperModel,
    separateBackground: row.separateBackground,
    segmentsTotal: row.segmentsTotal,
    segmentsCloned: row.segmentsCloned,
    segmentsFallback: row.segmentsFallback,
    ttsMode: row.ttsMode,
  };
}

// Helper: read progress from job's progress.json
function readProgress(jobId: string): { stage: string; percent: number; message: string } | null {
  const progressFile = path.join(JOBS_DIR, jobId, "progress.json");
  if (!fs.existsSync(progressFile)) return null;
  try {
    return JSON.parse(fs.readFileSync(progressFile, "utf-8"));
  } catch {
    return null;
  }
}

// Helper: sync progress file to DB
async function syncJobProgress(jobId: string) {
  const prog = readProgress(jobId);
  if (!prog) return;

  const resultFile = path.join(JOBS_DIR, jobId, "result.json");
  const failed = prog.stage === "failed";
  const completed = prog.stage === "completed" || fs.existsSync(resultFile);

  let resultPath: string | null = null;
  let duration: string | null = null;
  let segmentsTotal: number | undefined;
  let segmentsCloned: number | undefined;
  let segmentsFallback: number | undefined;
  let ttsMode: string | undefined;

  if (completed && fs.existsSync(resultFile)) {
    try {
      const result = JSON.parse(fs.readFileSync(resultFile, "utf-8"));
      resultPath = result.output_path;
      duration = String(result.duration || 0);
      segmentsTotal = result.segments_total;
      segmentsCloned = result.segments_cloned;
      segmentsFallback = result.segments_fallback;
      ttsMode = result.tts_mode;
    } catch { /* ignore */ }
  }

  await db
    .update(jobsTable)
    .set({
      status: failed ? "failed" : completed ? "completed" : "processing",
      stage: prog.stage,
      progress: prog.percent,
      message: prog.message,
      resultPath: resultPath ?? undefined,
      duration: duration ?? undefined,
      segmentsTotal,
      segmentsCloned,
      segmentsFallback,
      ttsMode,
      updatedAt: new Date(),
    })
    .where(eq(jobsTable.id, jobId));
}

// ─── POST /api/jobs/upload ─────────────────────────────────────────────────
router.post("/upload", upload.single("video"), async (req: Request, res: Response) => {
  if (!req.file) {
    res.status(400).json({ error: "No video file uploaded" });
    return;
  }

  const jobId = uuidv4();
  const jobDir = path.join(JOBS_DIR, jobId);
  fs.mkdirSync(jobDir, { recursive: true });

  try {
    const [row] = await db
      .insert(jobsTable)
      .values({
        id: jobId,
        originalFilename: req.file.originalname,
        status: "pending",
        inputPath: req.file.path,
        numSpeakers: 2,
        voiceRole: "en-US-GuyNeural",
        whisperModel: "base",
        separateBackground: true,
      })
      .returning();

    logger.info({ jobId, file: req.file.originalname }, "Job created");
    res.status(201).json(formatJob(row));
  } catch (err) {
    logger.error({ err }, "Failed to create job");
    fs.unlinkSync(req.file.path);
    res.status(500).json({ error: "Failed to create job" });
  }
});

// ─── GET /api/jobs ─────────────────────────────────────────────────────────
router.get("/", async (_req: Request, res: Response) => {
  const rows = await db
    .select()
    .from(jobsTable)
    .orderBy(desc(jobsTable.createdAt));

  // Sync progress for active jobs
  for (const row of rows) {
    if (row.status === "processing") {
      await syncJobProgress(row.id);
    }
  }

  const updated = await db
    .select()
    .from(jobsTable)
    .orderBy(desc(jobsTable.createdAt));

  res.json(updated.map(formatJob));
});

// ─── GET /api/jobs/:id ─────────────────────────────────────────────────────
router.get("/:id", async (req: Request, res: Response) => {
  const { id } = GetJobParams.parse(req.params);

  const [row] = await db.select().from(jobsTable).where(eq(jobsTable.id, id));
  if (!row) {
    res.status(404).json({ error: "Job not found" });
    return;
  }

  // Sync progress for active jobs
  if (row.status === "processing") {
    await syncJobProgress(id);
    const [updated] = await db.select().from(jobsTable).where(eq(jobsTable.id, id));
    res.json(formatJob(updated));
    return;
  }

  res.json(formatJob(row));
});

// ─── DELETE /api/jobs/:id ──────────────────────────────────────────────────
router.delete("/:id", async (req: Request, res: Response) => {
  const { id } = DeleteJobParams.parse(req.params);

  const [row] = await db.select().from(jobsTable).where(eq(jobsTable.id, id));
  if (!row) {
    res.status(404).json({ error: "Job not found" });
    return;
  }

  // Cleanup files
  if (row.inputPath && fs.existsSync(row.inputPath)) {
    fs.unlinkSync(row.inputPath);
  }
  const jobDir = path.join(JOBS_DIR, id);
  if (fs.existsSync(jobDir)) {
    fs.rmSync(jobDir, { recursive: true, force: true });
  }

  await db.delete(jobsTable).where(eq(jobsTable.id, id));
  res.json({ success: true });
});

// ─── GET /api/jobs/:id/speakers ────────────────────────────────────────────
router.get("/:id/speakers", async (req: Request, res: Response) => {
  const { id } = GetJobSpeakersParams.parse(req.params);

  const [row] = await db.select().from(jobsTable).where(eq(jobsTable.id, id));
  if (!row) {
    res.status(404).json({ error: "Job not found" });
    return;
  }

  // Try to read speakers from job output
  const speakersFile = path.join(JOBS_DIR, id, "speakers.json");
  if (fs.existsSync(speakersFile)) {
    try {
      const speakers = JSON.parse(fs.readFileSync(speakersFile, "utf-8"));
      res.json(speakers.map((s: any) => ({
        id: s.id,
        label: s.label,
        voiceId: s.voiceId || null,
        voiceName: s.voiceName || null,
        sampleUrl: s.sampleUrl || null,
      })));
      return;
    } catch { /* fall through */ }
  }

  // Return stored speakers JSON if available
  if (row.speakersJson) {
    try {
      res.json(JSON.parse(row.speakersJson));
      return;
    } catch { /* fall through */ }
  }

  // Default: return placeholder speakers
  const speakers = Array.from({ length: row.numSpeakers }, (_, i) => ({
    id: `speaker_${i + 1}`,
    label: `Speaker ${i + 1}`,
    voiceId: null,
    voiceName: null,
    sampleUrl: null,
  }));
  res.json(speakers);
});

// ─── PUT /api/jobs/:id/speakers/:speakerId/voice ───────────────────────────
router.put("/:id/speakers/:speakerId/voice", async (req: Request, res: Response) => {
  const { id, speakerId } = AssignSpeakerVoiceParams.parse(req.params);
  const { voiceId } = AssignSpeakerVoiceBody.parse(req.body);

  const [row] = await db.select().from(jobsTable).where(eq(jobsTable.id, id));
  if (!row) {
    res.status(404).json({ error: "Job not found" });
    return;
  }

  // Update speaker in speakers.json file
  const speakersFile = path.join(JOBS_DIR, id, "speakers.json");
  let speakers: any[] = [];
  if (fs.existsSync(speakersFile)) {
    try {
      speakers = JSON.parse(fs.readFileSync(speakersFile, "utf-8"));
    } catch { /* ignore */ }
  }

  let updated = speakers.find((s) => s.id === speakerId);
  if (!updated) {
    // Create if not found
    updated = { id: speakerId, label: speakerId, voiceId: null, voiceName: null, sampleUrl: null };
    speakers.push(updated);
  }
  updated.voiceId = voiceId;
  updated.voiceName = voiceId;

  fs.writeFileSync(speakersFile, JSON.stringify(speakers, null, 2));

  res.json({
    id: updated.id,
    label: updated.label,
    voiceId: updated.voiceId,
    voiceName: updated.voiceName,
    sampleUrl: updated.sampleUrl ?? null,
  });
});

// ─── POST /api/jobs/:id/start ──────────────────────────────────────────────
router.post("/:id/start", async (req: Request, res: Response) => {
  const { id } = StartJobParams.parse(req.params);
  const body = StartJobBody.parse(req.body);

  const [row] = await db.select().from(jobsTable).where(eq(jobsTable.id, id));
  if (!row) {
    res.status(404).json({ error: "Job not found" });
    return;
  }

  if (row.status === "processing") {
    res.status(400).json({ error: "Job is already processing" });
    return;
  }

  const jobDir = path.join(JOBS_DIR, id);
  fs.mkdirSync(jobDir, { recursive: true });

  // Update job config
  const [updated] = await db
    .update(jobsTable)
    .set({
      status: "processing",
      stage: "starting",
      progress: 0,
      message: "Starting dubbing pipeline...",
      numSpeakers: body.numSpeakers,
      voiceRole: body.voiceRole,
      whisperModel: body.whisperModel,
      separateBackground: body.separateBackground,
      updatedAt: new Date(),
    })
    .where(eq(jobsTable.id, id))
    .returning();

  // Spawn Python dubbing worker
  const workerScript = path.join(process.cwd(), "dubbing_worker.py");
  // Use the dedicated venv Python so torch/TTS/resemblyzer are available
  const venvPython = path.join(process.cwd(), ".venv", "bin", "python");
  const pythonCmd = process.env.PYTHON_BIN ||
    (fs.existsSync(venvPython) ? venvPython : "python3");

  const args = [
    workerScript,
    "--job-id", id,
    "--input", row.inputPath,
    "--output-dir", jobDir,
    "--voice", body.voiceRole,
    "--model", body.whisperModel,
    "--num-speakers", String(body.numSpeakers),
  ];

  if (body.separateBackground) {
    args.push("--separate-bg");
  }

  logger.info({ jobId: id, args }, "Spawning dubbing worker");

  const child = spawn(pythonCmd, args, {
    detached: true,
    stdio: ["ignore", "pipe", "pipe"],
    env: { ...process.env },
  });

  child.stdout?.on("data", (data) => {
    logger.info({ jobId: id }, `[worker] ${data.toString().trim()}`);
  });

  child.stderr?.on("data", (data) => {
    logger.warn({ jobId: id }, `[worker stderr] ${data.toString().trim()}`);
  });

  child.on("exit", async (code, signal) => {
    logger.info({ jobId: id, code, signal }, "Worker process exited");
    if (code !== 0) {
      const prog = readProgress(id);
      // code === null + a signal means the process was killed externally
      // (most commonly SIGKILL from the OOM killer) rather than failing on
      // a caught Python exception — there's no traceback for this case, so
      // give the user an actionable message instead of a generic failure.
      const crashMessage = signal
        ? `Worker was killed unexpectedly (signal ${signal}) while ${prog?.stage ?? "processing"} — this usually means it ran out of memory. Try a smaller Whisper model (e.g. "base" instead of "large-v3") or a shorter video.`
        : prog?.message || "Worker process failed";
      await db.update(jobsTable).set({
        status: "failed",
        stage: "failed",
        message: crashMessage,
        updatedAt: new Date(),
      }).where(eq(jobsTable.id, id));
    }
  });

  child.unref(); // Don't wait for child

  res.json(formatJob(updated));
});

// ─── GET /api/jobs/:id/speakers/:speakerId/sample ─────────────────────────
router.get("/:id/speakers/:speakerId/sample", async (req: Request, res: Response) => {
  const { id, speakerId } = AssignSpeakerVoiceParams.parse(req.params);

  const [row] = await db.select().from(jobsTable).where(eq(jobsTable.id, id));
  if (!row) { res.status(404).json({ error: "Job not found" }); return; }

  const speakersFile = path.join(JOBS_DIR, id, "speakers.json");
  if (!fs.existsSync(speakersFile)) {
    res.status(404).json({ error: "Speakers not yet detected" });
    return;
  }

  let speakers: any[] = [];
  try { speakers = JSON.parse(fs.readFileSync(speakersFile, "utf-8")); } catch { /* ignore */ }

  const speaker = speakers.find((s) => s.id === speakerId);
  if (!speaker?.refWav || !fs.existsSync(speaker.refWav)) {
    res.status(404).json({ error: "Reference clip not found" });
    return;
  }

  res.setHeader("Content-Type", "audio/wav");
  res.setHeader("Content-Disposition", `inline; filename="${speakerId}_ref.wav"`);
  fs.createReadStream(speaker.refWav).pipe(res);
});

// Helper: stream a video file with HTTP Range support, so <video> elements
// can preview/seek without downloading the whole file each time.
function streamVideoWithRange(req: Request, res: Response, filePath: string, downloadFilename: string) {
  const stat = fs.statSync(filePath);
  const fileSize = stat.size;
  const range = req.headers.range;

  // download=1 forces a Save As prompt; otherwise stream inline for <video> preview.
  const disposition = req.query.download ? "attachment" : "inline";
  res.setHeader("Content-Disposition", `${disposition}; filename="${downloadFilename}"`);
  res.setHeader("Content-Type", "video/mp4");
  res.setHeader("Accept-Ranges", "bytes");

  if (!range) {
    res.setHeader("Content-Length", fileSize);
    fs.createReadStream(filePath).pipe(res);
    return;
  }

  const match = /bytes=(\d*)-(\d*)/.exec(range);
  const start = match?.[1] ? parseInt(match[1], 10) : 0;
  const end = match?.[2] ? parseInt(match[2], 10) : fileSize - 1;
  const chunkSize = end - start + 1;

  res.status(206);
  res.setHeader("Content-Range", `bytes ${start}-${end}/${fileSize}`);
  res.setHeader("Content-Length", chunkSize);
  fs.createReadStream(filePath, { start, end }).pipe(res);
}

// ─── GET /api/jobs/:id/result ──────────────────────────────────────────────
router.get("/:id/result", async (req: Request, res: Response) => {
  const { id } = GetJobParams.parse(req.params);

  const [row] = await db.select().from(jobsTable).where(eq(jobsTable.id, id));
  if (!row) {
    res.status(404).json({ error: "Job not found" });
    return;
  }

  if (row.status !== "completed" || !row.resultPath) {
    res.status(404).json({ error: "Result not available" });
    return;
  }

  if (!fs.existsSync(row.resultPath)) {
    // Try to find in job dir
    const jobDir = path.join(JOBS_DIR, id);
    const files = fs.readdirSync(jobDir).filter((f) => f.endsWith(".mp4"));
    if (files.length === 0) {
      res.status(404).json({ error: "Result file not found on disk" });
      return;
    }
    streamVideoWithRange(req, res, path.join(jobDir, files[0]), `dubbed_${row.originalFilename}`);
    return;
  }

  streamVideoWithRange(req, res, row.resultPath, `dubbed_${row.originalFilename}`);
});

export { router as jobsRouter };
