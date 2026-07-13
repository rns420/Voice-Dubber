import { useState, useRef } from "react";
import { useParams, useLocation } from "wouter";
import { useQueryClient } from "@tanstack/react-query";
import {
  useGetJob,
  useStartJob,
  useGetJobSpeakers,
  useListVoices,
  useAssignSpeakerVoice,
  useDeleteJob,
  getGetJobQueryKey,
  getGetJobSpeakersQueryKey,
  getListVoicesQueryKey,
} from "@workspace/api-client-react";
import {
  ArrowLeft, Film, Settings2, Play, Pause, Download, Trash2, Loader2,
  AlertCircle, CheckCircle2, Mic2, FileAudio, Users, Wand2, Activity,
  Scissors, Languages, Volume2, AudioLines, Layers,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { useToast } from "@/hooks/use-toast";

// ── Pipeline stages ──────────────────────────────────────────────────────────
const PIPELINE_STAGES = [
  { key: "separating",        label: "Vocal Separation",    icon: Scissors,    pct: [3,  18] },
  { key: "transcribing",      label: "Hindi Transcription", icon: AudioLines,  pct: [18, 30] },
  { key: "detecting_speakers",label: "Speaker Detection",   icon: Users,       pct: [30, 38] },
  { key: "extracting_voices", label: "Voice Extraction",    icon: Mic2,        pct: [38, 44] },
  { key: "translating",       label: "Translation",         icon: Languages,   pct: [44, 50] },
  { key: "cloning_voices",    label: "Voice Cloning",       icon: Wand2,       pct: [50, 88] },
  { key: "assembling",        label: "Assembly & Mix",      icon: Layers,      pct: [88,100] },
];

function stageIcon(stage: string | null | undefined) {
  const found = PIPELINE_STAGES.find(s => s.key === stage);
  if (!found) return <Loader2 className="w-7 h-7 animate-spin" />;
  const Icon = found.icon;
  return <Icon className="w-7 h-7" />;
}

// ── Speaker audio player ─────────────────────────────────────────────────────
function SpeakerSamplePlayer({ sampleUrl, speakerLabel }: { sampleUrl: string; speakerLabel: string }) {
  const [playing, setPlaying] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const toggle = () => {
    if (!audioRef.current) {
      audioRef.current = new Audio(sampleUrl);
      audioRef.current.onended = () => setPlaying(false);
      audioRef.current.onerror = () => setPlaying(false);
    }
    if (playing) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
      setPlaying(false);
    } else {
      audioRef.current.play().then(() => setPlaying(true)).catch(() => setPlaying(false));
    }
  };

  return (
    <Button
      variant="outline"
      size="sm"
      onClick={toggle}
      title={`Listen to ${speakerLabel}'s original voice`}
      className="shrink-0 gap-1.5 text-xs"
    >
      {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
      {playing ? "Stop" : "Sample"}
    </Button>
  );
}

// ── Main component ───────────────────────────────────────────────────────────
export default function JobDetail() {
  const { id } = useParams<{ id: string }>();
  const [, setLocation] = useLocation();
  const { toast } = useToast();
  const queryClient = useQueryClient();

  const [whisperModel,        setWhisperModel]        = useState("large-v3");
  const [numSpeakers,         setNumSpeakers]         = useState("2");
  const [voiceRole,           setVoiceRole]           = useState("en-US-GuyNeural");
  const [separateBackground,  setSeparateBackground]  = useState(true);

  const { data: job, isLoading: jobLoading } = useGetJob(id!, {
    query: {
      enabled: !!id,
      queryKey: getGetJobQueryKey(id!),
      refetchInterval: (q) => {
        const s = q.state.data?.status;
        return s === "pending" || s === "processing" ? 2000 : false;
      },
    },
  });

  const { data: voices } = useListVoices({
    query: { staleTime: Infinity, queryKey: getListVoicesQueryKey() },
  });

  const { data: speakers } = useGetJobSpeakers(id!, {
    query: {
      enabled: !!id && job?.status !== "pending",
      queryKey: getGetJobSpeakersQueryKey(id!),
      refetchInterval: (q) =>
        job?.status === "processing" && (!q.state.data || q.state.data.length === 0)
          ? 4000 : false,
    },
  });

  const startJob    = useStartJob();
  const deleteJob   = useDeleteJob();
  const assignVoice = useAssignSpeakerVoice();

  const handleStart = () => {
    if (!id) return;
    startJob.mutate(
      { id, data: { whisperModel, numSpeakers: parseInt(numSpeakers), voiceRole, separateBackground } },
      {
        onSuccess: () => {
          toast({ title: "Dubbing started", description: "This will take several minutes." });
          queryClient.invalidateQueries({ queryKey: getGetJobQueryKey(id) });
        },
        onError: () => toast({ title: "Failed to start dubbing", variant: "destructive" }),
      }
    );
  };

  const handleDelete = () => {
    if (!id || !confirm("Delete this job and all its files?")) return;
    deleteJob.mutate({ id }, {
      onSuccess: () => { toast({ title: "Job deleted" }); setLocation("/jobs"); },
      onError:   () => toast({ title: "Failed to delete job", variant: "destructive" }),
    });
  };

  const handleVoiceChange = (speakerId: string, voiceId: string) => {
    if (!id) return;
    assignVoice.mutate({ id, speakerId, data: { voiceId } }, {
      onSuccess: () => {
        toast({ title: "Voice updated" });
        queryClient.invalidateQueries({ queryKey: getGetJobSpeakersQueryKey(id) });
      },
    });
  };

  if (jobLoading) return (
    <div className="flex flex-col items-center justify-center py-32 gap-4">
      <Loader2 className="w-10 h-10 animate-spin text-primary" />
      <p className="text-muted-foreground animate-pulse">Loading…</p>
    </div>
  );

  if (!job) return (
    <div className="text-center py-20 bg-card rounded-xl border border-dashed">
      <AlertCircle className="w-12 h-12 text-muted-foreground mx-auto mb-4" />
      <h3 className="text-xl font-bold mb-4">Job not found</h3>
      <Button variant="outline" onClick={() => setLocation("/jobs")}>
        <ArrowLeft className="w-4 h-4 mr-2" /> Back to Jobs
      </Button>
    </div>
  );

  const isPending    = job.status === "pending";
  const isProcessing = job.status === "processing";
  const isCompleted  = job.status === "completed";
  const isFailed     = job.status === "failed";

  // Which pipeline stage are we on?
  const activeStageIdx = PIPELINE_STAGES.findIndex(s => s.key === job.stage);

  return (
    <div className="space-y-6 max-w-4xl mx-auto pb-20 animate-in fade-in duration-300">

      {/* Header */}
      <div className="flex items-start justify-between gap-4 border-b border-border pb-6">
        <div className="flex gap-3 items-center min-w-0">
          <Button variant="ghost" size="icon" onClick={() => setLocation("/jobs")}
                  className="shrink-0 -ml-2 rounded-full">
            <ArrowLeft className="w-5 h-5" />
          </Button>
          <div className="min-w-0">
            <h1 className="text-2xl font-bold tracking-tight truncate flex items-center gap-3">
              {job.originalFilename}
              {isCompleted  && <Badge className="bg-emerald-500/10 text-emerald-500 shadow-none border-emerald-500/20"><CheckCircle2 className="w-3.5 h-3.5 mr-1" />Done</Badge>}
              {isFailed     && <Badge variant="destructive" className="bg-red-500/10 text-red-500 shadow-none"><AlertCircle className="w-3.5 h-3.5 mr-1" />Failed</Badge>}
              {isProcessing && <Badge className="bg-blue-500/10 text-blue-500 shadow-none"><Loader2 className="w-3.5 h-3.5 mr-1 animate-spin" />Processing</Badge>}
              {isPending    && <Badge variant="outline" className="text-muted-foreground">Pending</Badge>}
            </h1>
            <p className="text-sm text-muted-foreground mt-1 flex items-center gap-2">
              <Film className="w-3.5 h-3.5" /> {job.duration ? `${Math.round(job.duration)}s video` : "Video uploaded"}
            </p>
          </div>
        </div>
        <Button variant="outline" size="sm" onClick={handleDelete}
                className="shrink-0 text-destructive border-destructive/20 hover:bg-destructive/10">
          <Trash2 className="w-4 h-4 mr-2" /> Delete
        </Button>
      </div>

      <div className="grid gap-6 md:grid-cols-3">

        {/* Left / main column */}
        <div className="md:col-span-2 space-y-6">

          {/* ── Processing progress ── */}
          {isProcessing && (
            <Card className="border-primary/20 overflow-hidden">
              <CardContent className="p-6 space-y-5">

                {/* Active stage hero */}
                <div className="flex items-center gap-4">
                  <div className="w-14 h-14 rounded-xl bg-primary/10 flex items-center justify-center text-primary shrink-0">
                    {stageIcon(job.stage)}
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="font-semibold text-primary truncate">
                      {PIPELINE_STAGES.find(s => s.key === job.stage)?.label ?? job.stage ?? "Starting…"}
                    </p>
                    <p className="text-sm text-muted-foreground truncate mt-0.5">{job.message}</p>
                  </div>
                  <span className="text-2xl font-bold tabular-nums text-primary">{job.progress}%</span>
                </div>

                <Progress value={job.progress} className="h-2.5" />

                {/* Stage pipeline strip */}
                <div className="grid grid-cols-7 gap-1 pt-1">
                  {PIPELINE_STAGES.map((s, i) => {
                    const done    = i < activeStageIdx;
                    const active  = i === activeStageIdx;
                    const pending = i > activeStageIdx;
                    const Icon = s.icon;
                    return (
                      <div key={s.key} className="flex flex-col items-center gap-1">
                        <div className={`w-8 h-8 rounded-lg flex items-center justify-center transition-colors ${
                          done    ? "bg-emerald-500/15 text-emerald-500" :
                          active  ? "bg-primary/15 text-primary ring-1 ring-primary/30" :
                                    "bg-muted/40 text-muted-foreground/40"
                        }`}>
                          {done
                            ? <CheckCircle2 className="w-4 h-4" />
                            : active
                            ? <Icon className="w-4 h-4 animate-pulse" />
                            : <Icon className="w-4 h-4" />}
                        </div>
                        <span className={`text-[9px] text-center leading-tight ${
                          active ? "text-primary font-medium" : "text-muted-foreground/50"
                        }`}>{s.label}</span>
                      </div>
                    );
                  })}
                </div>

                <p className="text-xs text-center text-muted-foreground">
                  Voice cloning downloads models on first run (~2 GB). Subsequent jobs start faster.
                </p>
              </CardContent>
            </Card>
          )}

          {/* ── Failed ── */}
          {isFailed && (
            <Card className="border-destructive bg-destructive/5">
              <CardContent className="p-6 flex items-start gap-4">
                <AlertCircle className="w-8 h-8 text-destructive shrink-0 mt-0.5" />
                <div className="flex-1 min-w-0">
                  <h3 className="font-semibold text-lg text-destructive">Dubbing failed</h3>
                  <p className="text-sm mt-1 text-destructive/80 mb-4 break-words">{job.message}</p>
                  <Button onClick={handleStart} disabled={startJob.isPending} variant="outline" className="bg-background">
                    {startJob.isPending && <Loader2 className="w-4 h-4 mr-2 animate-spin" />}
                    Retry with current settings
                  </Button>
                </div>
              </CardContent>
            </Card>
          )}

          {/* ── Completed ── */}
          {isCompleted && (
            <Card className="overflow-hidden border-emerald-500/20">
              <div className="bg-emerald-500/5 p-8 flex flex-col items-center text-center border-b border-emerald-500/10">
                <div className="w-16 h-16 bg-background rounded-full flex items-center justify-center shadow border border-emerald-500/30 mb-5">
                  <CheckCircle2 className="w-7 h-7 text-emerald-500" />
                </div>
                <h2 className="text-xl font-bold mb-1">Dubbing complete</h2>
                <p className="text-sm text-muted-foreground mb-6 max-w-sm">
                  Hindi audio replaced with English voice-cloned speech.
                  Background music preserved at 20% volume.
                </p>

                {job.segmentsTotal ? (
                  <div className="w-full max-w-xs mb-6 p-3.5 rounded-lg bg-background border border-emerald-500/20">
                    <div className="flex items-center justify-between text-sm">
                      <span className="font-medium flex items-center gap-1.5">
                        <Wand2 className="w-3.5 h-3.5 text-emerald-500" /> Actual voice cloned
                      </span>
                      <span className="font-bold text-emerald-500">
                        {job.segmentsCloned}/{job.segmentsTotal} lines
                      </span>
                    </div>
                    <Progress
                      value={((job.segmentsCloned ?? 0) / job.segmentsTotal) * 100}
                      className="h-1.5 mt-2"
                    />
                    <p className="text-[10px] text-muted-foreground mt-2">
                      {job.segmentsFallback
                        ? `${job.segmentsFallback} line(s) couldn't be cloned and used a generic voice instead.`
                        : "Every line reused the original speaker's cloned voice — no generic voice was used."}
                    </p>
                  </div>
                ) : null}

                {job.resultUrl && (
                  <video
                    key={job.resultUrl}
                    src={job.resultUrl}
                    controls
                    playsInline
                    className="w-full max-w-md rounded-lg border border-emerald-500/20 bg-black mb-5"
                  />
                )}

                <Button size="lg" className="w-full max-w-xs gap-2 font-semibold" asChild>
                  <a href={`${job.resultUrl ?? "#"}?download=1`} download={`dubbed_${job.originalFilename}`}>
                    <Download className="w-5 h-5" /> Download Dubbed Video
                  </a>
                </Button>
              </div>

              {/* Re-dub option */}
              <div className="px-6 py-4 flex items-center justify-between text-sm">
                <span className="text-muted-foreground">
                  Assign different voices to speakers below, then re-dub.
                </span>
                <Button variant="secondary" size="sm" onClick={handleStart} disabled={startJob.isPending}>
                  {startJob.isPending && <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />}
                  Re-dub
                </Button>
              </div>
            </Card>
          )}

          {/* ── Speaker cards ── */}
          {(isProcessing || isCompleted || isFailed) && speakers && speakers.length > 0 && (
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-base flex items-center gap-2">
                  <Users className="w-4 h-4 text-primary" /> Detected Speakers
                  <Badge variant="outline" className="ml-auto text-xs font-normal">
                    {speakers.length} speaker{speakers.length !== 1 ? "s" : ""}
                  </Badge>
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-3">
                {speakers.map((sp, idx) => (
                  <div key={sp.id}
                       className="flex items-center gap-3 p-3.5 rounded-lg bg-secondary/40 border border-border">
                    <div className="w-9 h-9 rounded-md bg-primary/10 text-primary flex items-center justify-center font-bold text-sm shrink-0">
                      S{idx + 1}
                    </div>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium mb-1">{sp.label}</p>
                      <div className="flex items-center gap-1.5">
                        <Badge variant="outline" className="text-[10px] px-1.5 py-0 font-normal text-emerald-500 border-emerald-500/20 bg-emerald-500/5">
                          Voice cloned
                        </Badge>
                        <span className="text-[10px] text-muted-foreground">·</span>
                        <span className="text-[10px] text-muted-foreground">Fallback voice:</span>
                        <Select
                          value={sp.voiceId && sp.voiceId !== "clone" ? sp.voiceId : "en-US-GuyNeural"}
                          onChange={(e) => handleVoiceChange(sp.id, e.target.value)}
                          disabled={isProcessing}
                          className="text-[10px] h-5 py-0 px-1 border-none bg-transparent w-32"
                        >
                          {voices?.map(v => (
                            <option key={v.id} value={v.id}>{v.name}</option>
                          ))}
                        </Select>
                      </div>
                    </div>
                    {sp.sampleUrl && (
                      <SpeakerSamplePlayer sampleUrl={sp.sampleUrl} speakerLabel={sp.label} />
                    )}
                  </div>
                ))}

                <p className="text-xs text-muted-foreground pt-1">
                  Click <strong>Sample</strong> to hear each speaker's extracted original voice.
                  Voice cloning reproduces that voice in English — edge-tts is the fallback
                  while voice-clone models download.
                </p>
              </CardContent>
            </Card>
          )}
        </div>

        {/* ── Sidebar settings ── */}
        <div className="space-y-5">
          <Card className={isPending ? "border-primary/50 shadow-sm" : ""}>
            <CardHeader className="pb-4">
              <CardTitle className="text-base flex items-center gap-2">
                <Settings2 className="w-4 h-4 text-primary" /> Settings
                {!isPending && <span className="text-xs font-normal text-muted-foreground ml-auto">locked</span>}
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">

              <div className="space-y-1.5">
                <Label className="text-xs">Whisper Model</Label>
                <Select
                  value={isPending ? whisperModel : job.whisperModel}
                  onChange={(e) => setWhisperModel(e.target.value)}
                  disabled={!isPending}
                >
                  <option value="tiny">Tiny — fastest, lowest quality</option>
                  <option value="base">Base — fast, low quality</option>
                  <option value="small">Small — balanced</option>
                  <option value="medium">Medium — accurate</option>
                  <option value="large-v3">Large-v3 — best quality ★</option>
                </Select>
                <p className="text-[10px] text-muted-foreground">
                  large-v3 gives best Hindi transcription accuracy.
                </p>
              </div>

              <div className="space-y-1.5">
                <Label className="text-xs">Number of Speakers</Label>
                <Select
                  value={isPending ? numSpeakers : String(job.numSpeakers)}
                  onChange={(e) => setNumSpeakers(e.target.value)}
                  disabled={!isPending}
                >
                  {[1, 2, 3, 4, 5].map(n => (
                    <option key={n} value={n}>{n} {n === 1 ? "speaker" : "speakers"}</option>
                  ))}
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label className="text-xs">Emergency Fallback Voice</Label>
                <Select
                  value={isPending ? voiceRole : (job.voiceRole ?? "en-US-GuyNeural")}
                  onChange={(e) => setVoiceRole(e.target.value)}
                  disabled={!isPending || !voices?.length}
                >
                  {voices?.map(v => (
                    <option key={v.id} value={v.id}>{v.name} ({v.gender})</option>
                  ))}
                </Select>
                <p className="text-[10px] text-muted-foreground">
                  Cloning the real speaker's voice is always attempted first for every line.
                  This voice is only used on the rare line where cloning fails outright.
                </p>
              </div>

              <div className="flex items-center justify-between pt-1">
                <div>
                  <Label className="text-xs">Preserve Background</Label>
                  <p className="text-[10px] text-muted-foreground mt-0.5">
                    demucs vocal separation
                  </p>
                </div>
                <Switch
                  checked={isPending ? separateBackground : job.separateBackground}
                  onCheckedChange={setSeparateBackground}
                  disabled={!isPending}
                />
              </div>

              {isPending && (
                <div className="pt-2">
                  <Button
                    className="w-full font-semibold shadow-md shadow-primary/20"
                    size="lg"
                    onClick={handleStart}
                    disabled={startJob.isPending}
                  >
                    {startJob.isPending
                      ? <><Loader2 className="w-4 h-4 mr-2 animate-spin" /> Starting…</>
                      : <><Wand2 className="w-4 h-4 mr-2" /> Start Dubbing</>}
                  </Button>
                  <p className="text-[10px] text-center text-muted-foreground mt-2">
                    First run downloads AI models (~2 GB)
                  </p>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Quality info */}
          <Card className="bg-muted/20 border-dashed">
            <CardContent className="p-4 space-y-2.5">
              <p className="text-xs font-semibold text-foreground/80">Quality pipeline</p>
              {[
                { icon: Scissors,  label: "demucs vocal separation" },
                { icon: AudioLines,label: "faster-whisper large-v3" },
                { icon: Users,     label: "resemblyzer speaker ID" },
                { icon: Wand2,     label: "ChatterBox voice cloning" },
                { icon: Activity,  label: "pyrubberband time-stretch" },
                { icon: Volume2,   label: "FFmpeg loudnorm mix" },
              ].map(({ icon: Icon, label }) => (
                <div key={label} className="flex items-center gap-2 text-[11px] text-muted-foreground">
                  <Icon className="w-3.5 h-3.5 shrink-0 text-primary/60" />
                  <span>{label}</span>
                </div>
              ))}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
