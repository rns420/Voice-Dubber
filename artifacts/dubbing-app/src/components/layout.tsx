import { Link, useLocation } from "wouter";
import { Mic2, LayoutDashboard, UploadCloud } from "lucide-react";
import { cn } from "@/lib/utils";

export function Layout({ children }: { children: React.ReactNode }) {
  const [location] = useLocation();

  return (
    <div className="min-h-screen flex w-full bg-background">
      {/* Sidebar */}
      <aside className="w-64 border-r border-border bg-card flex flex-col hidden md:flex">
        <div className="p-6 flex items-center gap-3 text-primary">
          <Mic2 className="w-6 h-6" />
          <span className="font-bold text-lg tracking-tight text-foreground">DubStudio</span>
        </div>
        
        <nav className="flex-1 px-4 space-y-2 mt-4">
          <Link href="/">
            <div className={cn(
              "flex items-center gap-3 px-3 py-2 rounded-md text-sm font-medium transition-colors cursor-pointer",
              location === "/" ? "bg-primary/10 text-primary" : "text-muted-foreground hover:bg-secondary hover:text-foreground"
            )}>
              <UploadCloud className="w-4 h-4" />
              New Dubbing Job
            </div>
          </Link>
          <Link href="/jobs">
            <div className={cn(
              "flex items-center gap-3 px-3 py-2 rounded-md text-sm font-medium transition-colors cursor-pointer",
              location.startsWith("/jobs") ? "bg-primary/10 text-primary" : "text-muted-foreground hover:bg-secondary hover:text-foreground"
            )}>
              <LayoutDashboard className="w-4 h-4" />
              All Jobs
            </div>
          </Link>
        </nav>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <header className="h-14 border-b border-border bg-card/50 flex items-center px-6 md:hidden">
          <div className="flex items-center gap-2 text-primary">
            <Mic2 className="w-5 h-5" />
            <span className="font-bold">DubStudio</span>
          </div>
        </header>
        <div className="flex-1 overflow-auto p-6 md:p-10">
          <div className="max-w-5xl mx-auto w-full">
            {children}
          </div>
        </div>
      </main>
    </div>
  );
}
