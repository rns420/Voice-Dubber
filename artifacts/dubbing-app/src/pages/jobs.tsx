import { useListJobs } from "@workspace/api-client-react";
import { Link } from "wouter";
import { format } from "date-fns";
import { Film, Clock, Loader2, AlertCircle, CheckCircle2, ChevronRight } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";

export default function JobsList() {
  const { data: jobs, isLoading, error } = useListJobs();

  const getStatusBadge = (status: string) => {
    switch (status) {
      case "completed":
        return <Badge className="bg-emerald-500/10 text-emerald-500 hover:bg-emerald-500/20"><CheckCircle2 className="w-3 h-3 mr-1" /> Completed</Badge>;
      case "processing":
        return <Badge className="bg-blue-500/10 text-blue-500 hover:bg-blue-500/20"><Loader2 className="w-3 h-3 mr-1 animate-spin" /> Processing</Badge>;
      case "failed":
        return <Badge variant="destructive" className="bg-red-500/10 text-red-500 hover:bg-red-500/20"><AlertCircle className="w-3 h-3 mr-1" /> Failed</Badge>;
      default:
        return <Badge variant="secondary" className="bg-slate-500/10 text-slate-400 hover:bg-slate-500/20"><Clock className="w-3 h-3 mr-1" /> Pending</Badge>;
    }
  };

  return (
    <div className="space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-500">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">All Jobs</h1>
        <p className="text-muted-foreground mt-2">
          Monitor your video dubbing tasks and download completed files.
        </p>
      </div>

      {isLoading ? (
        <div className="flex items-center justify-center py-20">
          <Loader2 className="w-8 h-8 animate-spin text-primary" />
        </div>
      ) : error ? (
        <div className="p-6 rounded-lg bg-destructive/10 border border-destructive/20 text-destructive flex items-start gap-3">
          <AlertCircle className="w-5 h-5 mt-0.5 shrink-0" />
          <div>
            <h4 className="font-semibold">Failed to load jobs</h4>
            <p className="text-sm mt-1">Please check your connection and try again.</p>
          </div>
        </div>
      ) : !jobs || jobs.length === 0 ? (
        <div className="text-center py-20 bg-card rounded-xl border border-dashed text-muted-foreground">
          <Film className="w-12 h-12 mx-auto mb-4 opacity-50" />
          <h3 className="text-lg font-medium text-foreground mb-1">No jobs yet</h3>
          <p className="text-sm mb-6">Upload your first video to start dubbing.</p>
          <Link href="/" className="inline-flex items-center justify-center whitespace-nowrap rounded-md text-sm font-medium h-10 px-4 py-2 bg-primary text-primary-foreground hover:bg-primary/90 shadow-sm">
            Upload Video
          </Link>
        </div>
      ) : (
        <div className="grid gap-4">
          {jobs.map((job) => (
            <Link key={job.id} href={`/jobs/${job.id}`}>
              <Card className="p-4 hover:border-primary/50 transition-colors cursor-pointer group hover-elevate">
                <div className="flex items-start justify-between gap-4">
                  <div className="flex items-start gap-4 flex-1 min-w-0">
                    <div className="w-12 h-12 rounded-lg bg-secondary flex items-center justify-center shrink-0 group-hover:bg-primary/10 group-hover:text-primary transition-colors">
                      <Film className="w-6 h-6" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <h3 className="font-semibold text-lg truncate" title={job.originalFilename}>
                        {job.originalFilename}
                      </h3>
                      <div className="flex items-center gap-3 text-sm text-muted-foreground mt-1">
                        <span>{format(new Date(job.createdAt), "MMM d, yyyy 'at' h:mm a")}</span>
                        {job.duration && (
                          <>
                            <span className="w-1 h-1 rounded-full bg-border" />
                            <span>{Math.round(job.duration)}s</span>
                          </>
                        )}
                        <span className="w-1 h-1 rounded-full bg-border" />
                        <span className="uppercase">{job.whisperModel}</span>
                      </div>
                    </div>
                  </div>
                  <div className="flex flex-col items-end gap-3 shrink-0">
                    {getStatusBadge(job.status)}
                    <ChevronRight className="w-5 h-5 text-muted-foreground group-hover:text-primary transition-colors" />
                  </div>
                </div>
                
                {(job.status === "processing" || job.status === "pending") && (
                  <div className="mt-4 pt-4 border-t border-border flex items-center gap-4">
                    <div className="flex-1">
                      <Progress value={job.progress} className="h-1.5" />
                    </div>
                    <span className="text-xs font-medium text-muted-foreground whitespace-nowrap w-24 text-right">
                      {job.stage || "Starting..."}
                    </span>
                  </div>
                )}
              </Card>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}
