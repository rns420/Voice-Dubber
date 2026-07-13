import { pgTable, text, integer, boolean, numeric, timestamp } from "drizzle-orm/pg-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod/v4";

export const jobsTable = pgTable("dubbing_jobs", {
  id: text("id").primaryKey(),
  originalFilename: text("original_filename").notNull(),
  status: text("status").notNull().default("pending"), // pending, processing, completed, failed
  stage: text("stage"),
  progress: integer("progress").notNull().default(0),
  message: text("message"),
  inputPath: text("input_path").notNull(),
  resultPath: text("result_path"),
  duration: numeric("duration"),
  numSpeakers: integer("num_speakers").notNull().default(2),
  voiceRole: text("voice_role").default("en-US-GuyNeural"),
  whisperModel: text("whisper_model").notNull().default("base"),
  separateBackground: boolean("separate_background").notNull().default(true),
  speakersJson: text("speakers_json"),
  segmentsTotal: integer("segments_total"),
  segmentsCloned: integer("segments_cloned"),
  segmentsFallback: integer("segments_fallback"),
  ttsMode: text("tts_mode"),
  createdAt: timestamp("created_at").defaultNow().notNull(),
  updatedAt: timestamp("updated_at").defaultNow().notNull(),
});

export const insertJobSchema = createInsertSchema(jobsTable).omit({
  createdAt: true,
  updatedAt: true,
});

export type InsertJob = z.infer<typeof insertJobSchema>;
export type Job = typeof jobsTable.$inferSelect;
