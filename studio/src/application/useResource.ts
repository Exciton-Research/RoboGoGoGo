"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../workbench/client";

export function useResource<T>(path: string) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const mounted = useRef(false),
    request = useRef(0);
  const refresh = useCallback(async () => {
    const identity = ++request.current;
    if (mounted.current) {
      setLoading(true);
      setError("");
    }
    try {
      const value = await api<T>(path);
      if (mounted.current && request.current === identity) setData(value);
      return value;
    } catch (error) {
      if (mounted.current && request.current === identity)
        setError((error as Error).message);
      throw error;
    } finally {
      if (mounted.current && request.current === identity) setLoading(false);
    }
  }, [path]);
  useEffect(() => {
    mounted.current = true;
    void refresh().catch(() => {});
    return () => {
      mounted.current = false;
      request.current++;
    };
  }, [refresh]);
  return { data, error, loading, refresh };
}
