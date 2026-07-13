import { useState, useEffect, useRef } from "react";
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
  getGetJobSpeakersQueryKey
} from "@workspace/api-client-react";
import { 
  ArrowLeft, Film, Settings2, Play, Download, Trash2, Loader2, 
  AlertCircle, CheckCircle2, Mic2, FileAudio, Users, Wand2, Activity
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { useToast } from "@/hooks/use-toast";

// Helper components mapping job stages to icons
const stageIcons: Record<string, React.ReactNode> = {
  "Extracting Audio": <FileAudio className="w-4 h-4" />,
  "Transcribing": <Activity className="w-4 h-4" />,
  "Translating": <Settings2 className="w-4 h-4" />,
  "Generating Speech": <Mic2 className="w-4 h-4" />,
  "Assembling Video": <Wand2 className="w-4 h-4" />
};

export default function JobDetail() {
  const { id } = useParams<{ id: string }>();
  const [, setLocation] = useLocation();
  const { toast } = useToast();
  const queryClient = useQueryClient();

  // Settings state for "pending" jobs
  const [whisperModel, setWhisperModel] = useState("medium");
  const [numSpeakers, setNumSpeakers] = useState("2");
  const [voiceRole, setVoiceRole] = useState("");
  const [separateBackground, setSeparateBackground] = useState(true);

  // Queries
  const { data: job, isLoading: jobLoading } = useGetJob(id!, {
    query: { 
      enabled: !!id, 
      queryKey: getGetJobQueryKey(id!),
      // Poll every 2 seconds if pending or processing
      refetchInterval: (query) => {
        const state = query.state.data;
        if (state && (state.status === "pending" || state.status === "processing")) {
          return 2000;
        }
        return false;
      }
    }
  });

  const { data: voices } = useListVoices({
    query: {
      staleTime: Infinity
    }
  });

  // Only load speakers if job is processing/completed
  const { data: speakers } = useGetJobSpeakers(id!, {
    query: {
      enabled: !!id && job?.status !== "pending",
      queryKey: getGetJobSpeakersQueryKey(id!)
    }
  });

  // Mutations
  const startJob = useStartJob();
  const deleteJob = useDeleteJob();
  const assignVoice = useAssignSpeakerVoice();

  // Prefill default voice role once voices load
  useEffect(() => {
    if (voices && voices.length > 0 && !voiceRole) {
      setVoiceRole(voices[0].id);
    }
  }, [voices, voiceRole]);

  const handleStartDubbing = () => {
    if (!id || !voiceRole) return;
    
    startJob.mutate({
      id,
      data: {
        whisperModel,
        numSpeakers: parseInt(numSpeakers, 10),
        voiceRole,
        separateBackground
      }
    }, {
      onSuccess: () => {
        toast({ title: "Dubbing started" });
        queryClient.invalidateQueries({ queryKey: getGetJobQueryKey(id) });
      },
      onError: () => {
        toast({ title: "Failed to start dubbing", variant: "destructive" });
      }
    });
  };

  const handleDelete = () => {
    if (!id) return;
    if (confirm("Are you sure you want to delete this job and all its files?")) {
      deleteJob.mutate({ id }, {
        onSuccess: () => {
          toast({ title: "Job deleted" });
          setLocation("/jobs");
        },
        onError: () => {
          toast({ title: "Failed to delete job", variant: "destructive" });
        }
      });
    }
  };

  const handleVoiceChange = (speakerId: string, voiceId: string) => {
    if (!id) return;
    assignVoice.mutate({
      id,
      speakerId,
      data: { voiceId }
    }, {
      onSuccess: () => {
        toast({ title: "Voice updated", description: "The new voice will be used if you re-dub." });
        queryClient.invalidateQueries({ queryKey: getGetJobSpeakersQueryKey(id) });
      }
    });
  };

  if (jobLoading) {
    return (
      <div className="flex flex-col items-center justify-center py-32 space-y-4">
        <Loader2 className="w-10 h-10 animate-spin text-primary" />
        <p className="text-muted-foreground animate-pulse">Loading job details...</p>
      </div>
    );
  }

  if (!job) {
    return (
      <div className="text-center py-20 bg-card rounded-xl border border-dashed border-border">
        <AlertCircle className="w-12 h-12 text-muted-foreground mx-auto mb-4" />
        <h3 className="text-xl font-bold mb-2">Job Not Found</h3>
        <Button onClick={() => setLocation("/jobs")} variant="outline" className="mt-4">
          <ArrowLeft className="w-4 h-4 mr-2" /> Back to Jobs
        </Button>
      </div>
    );
  }

  const isPending = job.status === "pending";
  const isProcessing = job.status === "processing";
  const isCompleted = job.status === "completed";
  const isFailed = job.status === "failed";

  return (
    <div className="space-y-6 max-w-4xl mx-auto pb-20 animate-in fade-in duration-300">
      {/* Header */}
      <div className="flex items-start justify-between gap-4 border-b border-border pb-6">
        <div className="flex gap-4 items-center min-w-0">
          <Button variant="ghost" size="icon" onClick={() => setLocation("/jobs")} className="shrink-0 -ml-2 rounded-full">
            <ArrowLeft className="w-5 h-5" />
          </Button>
          <div className="min-w-0">
            <h1 className="text-2xl font-bold tracking-tight truncate flex items-center gap-3">
              {job.originalFilename}
              {isCompleted && <Badge className="bg-emerald-500/10 text-emerald-500 hover:bg-emerald-500/20 shadow-none"><CheckCircle2 className="w-3.5 h-3.5 mr-1" /> Done</Badge>}
              {isFailed && <Badge variant="destructive" className="bg-red-500/10 text-red-500 shadow-none"><AlertCircle className="w-3.5 h-3.5 mr-1" /> Failed</Badge>}
              {isProcessing && <Badge className="bg-blue-500/10 text-blue-500 shadow-none"><Loader2 className="w-3.5 h-3.5 mr-1 animate-spin" /> Processing</Badge>}
            </h1>
            <p className="text-sm text-muted-foreground mt-1 flex items-center gap-2">
              <Film className="w-3.5 h-3.5" /> Video uploaded
            </p>
          </div>
        </div>
        
        <Button variant="outline" size="sm" onClick={handleDelete} className="shrink-0 text-destructive border-destructive/20 hover:bg-destructive/10 hover:text-destructive">
          <Trash2 className="w-4 h-4 mr-2" />
          Delete
        </Button>
      </div>

      {/* Content Area */}
      <div className="grid gap-6 md:grid-cols-3">
        
        {/* Main Column */}
        <div className="md:col-span-2 space-y-6">
          
          {/* Progress / Status Banner */}
          {isProcessing && (
            <Card className="bg-card border-primary/20 shadow-[0_0_20px_rgba(59,130,246,0.05)] overflow-hidden">
              <div className="p-6 flex flex-col items-center justify-center text-center space-y-4">
                <div className="w-16 h-16 rounded-2xl bg-primary/10 flex items-center justify-center mb-2">
                  {stageIcons[job.stage || ""] || <Loader2 className="w-8 h-8 text-primary animate-spin" />}
                </div>
                <div className="w-full space-y-2">
                  <div className="flex justify-between text-sm font-medium">
                    <span className="text-primary">{job.stage || "Starting up..."}</span>
                    <span>{job.progress}%</span>
                  </div>
                  <Progress value={job.progress} className="h-2" />
                </div>
                <p className="text-sm text-muted-foreground">
                  This process uses heavy server-side GPU resources and may take a few minutes. 
                  You can leave this page and come back later.
                </p>
              </div>
            </Card>
          )}

          {isFailed && (
            <Card className="border-destructive bg-destructive/5">
              <CardContent className="p-6 flex items-start gap-4">
                <AlertCircle className="w-8 h-8 text-destructive shrink-0" />
                <div>
                  <h3 className="font-semibold text-lg text-destructive">Dubbing Failed</h3>
                  <p className="text-sm mt-1 text-destructive/80 mb-4">{job.message || "An unexpected error occurred during processing."}</p>
                  <Button onClick={handleStartDubbing} disabled={startJob.isPending} variant="outline" className="bg-background">
                    {startJob.isPending && <Loader2 className="w-4 h-4 mr-2 animate-spin" />}
                    Retry Processing
                  </Button>
                </div>
              </CardContent>
            </Card>
          )}

          {isCompleted && (
            <Card className="overflow-hidden border-emerald-500/20 shadow-[0_0_20px_rgba(16,185,129,0.05)]">
              <div className="bg-emerald-500/10 p-10 flex flex-col items-center justify-center text-center border-b border-emerald-500/20">
                <div className="w-20 h-20 bg-background rounded-full flex items-center justify-center shadow-lg border border-emerald-500/30 mb-6">
                  <Play className="w-8 h-8 text-emerald-500 ml-1" />
                </div>
                <h2 className="text-2xl font-bold mb-2">Ready to download</h2>
                <p className="text-muted-foreground mb-8 max-w-md">
                  Your video has been successfully dubbed with separate speaker voices and preserved background audio.
                </p>
                <Button size="lg" className="w-full max-w-sm gap-2 font-bold shadow-lg" asChild>
                  <a href={job.resultUrl || "#"} target="_blank" rel="noopener noreferrer">
                    <Download className="w-5 h-5" /> Download Dubbed Video
                  </a>
                </Button>
              </div>
            </Card>
          )}

          {/* Speakers Configuration (Shows when processing or completed) */}
          {(isProcessing || isCompleted) && speakers && speakers.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-lg">
                  <Users className="w-5 h-5 text-primary" /> 
                  Detected Speakers
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                {speakers.map((speaker, idx) => (
                  <div key={speaker.id} className="flex items-center gap-4 p-4 rounded-lg bg-secondary/50 border border-border">
                    <div className="w-10 h-10 rounded bg-background flex items-center justify-center border font-bold text-muted-foreground">
                      S{idx + 1}
                    </div>
                    <div className="flex-1">
                      <Label className="text-xs text-muted-foreground mb-1 block">Assigned Voice</Label>
                      <Select 
                        value={speaker.voiceId || ""} 
                        onChange={(e) => handleVoiceChange(speaker.id, e.target.value)}
                        disabled={isProcessing}
                      >
                        {voices?.map(v => (
                          <option key={v.id} value={v.id}>{v.name} ({v.gender})</option>
                        ))}
                      </Select>
                    </div>
                    {speaker.sampleUrl && (
                      <Button variant="outline" size="icon" className="shrink-0" title="Listen to original voice sample">
                        <Play className="w-4 h-4" />
                      </Button>
                    )}
                  </div>
                ))}
                
                {isCompleted && (
                  <div className="pt-4 mt-2 border-t flex justify-end">
                    <Button variant="secondary" onClick={handleStartDubbing} disabled={startJob.isPending}>
                      {startJob.isPending && <Loader2 className="w-4 h-4 mr-2 animate-spin" />}
                      Re-dub with new voices
                    </Button>
                  </div>
                )}
              </CardContent>
            </Card>
          )}
        </div>

        {/* Sidebar Settings (Active only when pending) */}
        <div className="md:col-span-1 space-y-6">
          <Card className={isPending ? "border-primary shadow-sm" : "opacity-75"}>
            <CardHeader className="pb-4">
              <CardTitle className="text-lg flex items-center gap-2">
                <Settings2 className="w-5 h-5 text-primary" />
                Dubbing Settings
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-5">
              
              <div className="space-y-2">
                <Label htmlFor="model">Transcription Model</Label>
                <Select 
                  id="model" 
                  value={isPending ? whisperModel : job.whisperModel} 
                  onChange={(e) => setWhisperModel(e.target.value)}
                  disabled={!isPending}
                >
                  <option value="tiny">Tiny (Fastest, lowest accuracy)</option>
                  <option value="base">Base (Fast, low accuracy)</option>
                  <option value="small">Small (Balanced)</option>
                  <option value="medium">Medium (Accurate, slower)</option>
                  <option value="large-v3">Large V3 (Most accurate, slowest)</option>
                </Select>
                <p className="text-xs text-muted-foreground">Larger models take longer but make fewer mistakes on names and terms.</p>
              </div>

              <div className="space-y-2">
                <Label htmlFor="speakers">Expected Speakers</Label>
                <Select 
                  id="speakers" 
                  value={isPending ? numSpeakers : String(job.numSpeakers)} 
                  onChange={(e) => setNumSpeakers(e.target.value)}
                  disabled={!isPending}
                >
                  {[1,2,3,4,5].map(n => (
                    <option key={n} value={n}>{n} {n === 1 ? 'Speaker' : 'Speakers'}</option>
                  ))}
                </Select>
              </div>

              <div className="space-y-2">
                <Label htmlFor="voice">Default Voice Role</Label>
                <Select 
                  id="voice" 
                  value={isPending ? voiceRole : (job.voiceRole || "")} 
                  onChange={(e) => setVoiceRole(e.target.value)}
                  disabled={!isPending || !voices?.length}
                >
                  {!voices?.length && <option value="">Loading voices...</option>}
                  {voices?.map(v => (
                    <option key={v.id} value={v.id}>{v.name} ({v.gender})</option>
                  ))}
                </Select>
                <p className="text-xs text-muted-foreground">Primary voice used for the main speaker.</p>
              </div>

              <div className="flex items-center justify-between pt-2">
                <div className="space-y-0.5">
                  <Label htmlFor="bg-music">Preserve Audio</Label>
                  <p className="text-xs text-muted-foreground max-w-[140px]">Keep original music and sound effects</p>
                </div>
                <Switch 
                  id="bg-music" 
                  checked={isPending ? separateBackground : job.separateBackground} 
                  onCheckedChange={setSeparateBackground}
                  disabled={!isPending}
                />
              </div>

              {isPending && (
                <div className="pt-4">
                  <Button 
                    className="w-full font-semibold shadow-lg shadow-primary/20" 
                    size="lg"
                    onClick={handleStartDubbing}
                    disabled={startJob.isPending || !voiceRole}
                  >
                    {startJob.isPending ? <Loader2 className="w-5 h-5 mr-2 animate-spin" /> : <Wand2 className="w-5 h-5 mr-2" />}
                    Start Dubbing
                  </Button>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
